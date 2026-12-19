"""
kenanlo - Discord + Gemini AI botu (rəsmi Discord Bot API)

Əsas imkanlar:
  * Mention, DM, bota cavab (reply) və ya seçilmiş AI kanalında Gemini ilə söhbət
  * Hər istifadəçi üçün söhbət yaddaşı (vaxt limiti ilə)
  * Kanal üzrə şəxsiyyət (persona) seçimi
  * Sürət limiti, bloklama siyahısı, avtomatik ehtiyat modellər
  * Xülasə, tərcümə, serverlə bağlı məlumat və kiçik əyləncə əmrləri
  * Render üçün health server və istəyə bağlı keep-alive

Bütün gizli məlumatlar mühit dəyişənlərindən oxunur (koda yazılmır).
"""

import asyncio
import json
import logging
import os
import random
import re
import secrets
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, FrozenSet, List, Optional, Set, Tuple

import aiohttp
import discord
from aiohttp import web
from discord.ext import commands, tasks
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

log = logging.getLogger("kenanlo")

DISCORD_LIMIT = 1900  # Discord limiti 2000-dir, ehtiyat saxlayırıq


# =====================================================================
# 1. KONFİQURASİYA
# =====================================================================
def env_str(name: str, default: str = "") -> str:
    """Mühit dəyişənini mətn kimi oxuyur (boşluqları təmizləyir)."""
    return (os.getenv(name) or default).strip()


def env_int(name: str, default: int) -> int:
    raw = env_str(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("%s dəyəri tam ədəd deyil (%r), standart istifadə olunur", name, raw)
        return default


def env_float(name: str, default: float) -> float:
    raw = env_str(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("%s dəyəri ədəd deyil (%r), standart istifadə olunur", name, raw)
        return default


def env_bool(name: str, default: bool) -> bool:
    raw = env_str(name).lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on", "beli", "bəli")


def env_int_set(name: str) -> FrozenSet[int]:
    """'123, 456' kimi vergüllə ayrılmış ID-ləri oxuyur."""
    result: Set[int] = set()
    for part in env_str(name).split(","):
        part = part.strip()
        if part.isdigit():
            result.add(int(part))
    return frozenset(result)


def env_list(name: str, default: str) -> Tuple[str, ...]:
    raw = env_str(name, default)
    return tuple(p.strip() for p in raw.split(",") if p.strip())


@dataclass(frozen=True)
class Config:
    discord_token: str
    gemini_api_key: str
    model: str
    fallback_models: Tuple[str, ...]
    ai_channel_ids: FrozenSet[int]
    owner_ids: FrozenSet[int]
    prefix: str
    port: int
    max_history_turns: int
    history_ttl: int
    cooldown_seconds: float
    per_minute_limit: int
    max_input_chars: int
    request_timeout: int
    keep_alive: bool
    external_url: str
    data_file: str
    log_level: str

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            discord_token=env_str("DISCORD_TOKEN"),
            gemini_api_key=env_str("GEMINI_API_KEY"),
            model=env_str("GEMINI_MODEL", "gemini-3.8-flash"),
            fallback_models=env_list(
                "GEMINI_FALLBACK_MODELS", "gemini-3.6-flash,gemini-3.5-flash-lite"
            ),
            ai_channel_ids=env_int_set("AI_CHANNEL_ID"),
            owner_ids=env_int_set("OWNER_IDS"),
            prefix=env_str("BOT_PREFIX", "!"),
            port=env_int("PORT", 10000),
            max_history_turns=env_int("MAX_HISTORY_TURNS", 20),
            history_ttl=env_int("HISTORY_TTL_SECONDS", 3600),
            cooldown_seconds=env_float("USER_COOLDOWN_SECONDS", 3.0),
            per_minute_limit=env_int("USER_PER_MINUTE_LIMIT", 12),
            max_input_chars=env_int("MAX_INPUT_CHARS", 2000),
            request_timeout=env_int("GEMINI_TIMEOUT_SECONDS", 60),
            keep_alive=env_bool("KEEP_ALIVE", True),
            external_url=env_str("RENDER_EXTERNAL_URL") or env_str("PUBLIC_URL"),
            data_file=env_str("DATA_FILE", "bot_data.json"),
            log_level=env_str("LOG_LEVEL", "INFO").upper(),
        )

    def missing(self) -> List[str]:
        names = []
        if not self.discord_token:
            names.append("DISCORD_TOKEN")
        if not self.gemini_api_key:
            names.append("GEMINI_API_KEY")
        return names


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Health pinqləri logu doldurmasın
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)


# =====================================================================
# 2. ŞƏXSİYYƏTLƏR (PERSONA)
# =====================================================================
BASE_RULES = (
    "Cavabların Discord üçün uyğun olsun: aydın və lazımsız uzatmadan. "
    "İstifadəçi hansı dildə yazırsa, həmin dildə cavab ver. "
    "Bilmədiyin şeyi uydurma, əmin deyilsənsə, bunu de. "
    "Təhlükəli, qanunsuz və ya zərərli tapşırıqlardan nəzakətlə imtina et. "
    "Heç vaxt @everyone və ya @here yazma."
)


@dataclass(frozen=True)
class Persona:
    key: str
    title: str
    prompt: str


PERSONAS: Dict[str, Persona] = {
    p.key: p
    for p in (
        Persona(
            "dost",
            "Dostcanlı söhbət",
            "Sən Discord serverində insanlarla söhbət edən dostcanlı köməkçisən. "
            "Təbii danış, bir neçə cümlə ilə cavab ver. " + BASE_RULES,
        ),
        Persona(
            "muellim",
            "Səbirli müəllim",
            "Sən səbirli müəllimsən. Mövzunu sadə dillə, addım-addım və nümunələrlə izah et. "
            "Lazım gələndə sonda qısa bir yoxlama sualı ver. " + BASE_RULES,
        ),
        Persona(
            "proqramci",
            "Proqramçı köməkçi",
            "Sən təcrübəli proqramçısan. Kod nümunələrini markdown kod bloklarında ver, "
            "səbəbləri qısa izah et və tipik səhvlərə diqqət çək. " + BASE_RULES,
        ),
        Persona(
            "qisa",
            "Çox qısa cavablar",
            "Maksimum 1-2 cümlə ilə cavab ver. Mümkünsə, birbaşa nəticəni yaz. " + BASE_RULES,
        ),
        Persona(
            "yumor",
            "Zarafatcıl",
            "Sən zarafatcıl, amma nəzakətli köməkçisən. Yüngül yumor qat, "
            "amma heç kəsi təhqir etmə və həssas mövzularda ciddi ol. " + BASE_RULES,
        ),
    )
}
DEFAULT_PERSONA = "dost"

SUMMARY_PROMPT = (
    "Sən söhbət xülasəçisisən. Verilən Discord söhbətini 4-6 maddədə, qısa və neytral şəkildə "
    "xülasə et. Əsas mövzuları, qərarları və açıq qalan sualları qeyd et. "
    "Söhbətdə olmayan şeyi əlavə etmə. " + BASE_RULES
)

TRANSLATE_PROMPT = (
    "Sən peşəkar tərcüməçisən. Yalnız tərcümə edilmiş mətni yaz, izahat və ya əlavə şərh vermə. "
    "Mənanı və tonu qoru. Heç vaxt @everyone və ya @here yazma."
)


# =====================================================================
# 3. SADƏ FAYL YADDAŞI (kanallar, persona, bloklananlar)
# =====================================================================
class Store:
    """AI kanalları, persona seçimləri və bloklananlar üçün kiçik JSON saxlama.

    Qeyd: Render-in pulsuz planında disk müvəqqətidir, yenidən başlayanda silinə bilər.
    Fayl yazıla bilməsə, bot yenə də yaddaşda işləməyə davam edir.
    """

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.ai_channels: Set[int] = set()
        self.blocked: Set[int] = set()
        self.personas: Dict[int, str] = {}

    def load(self) -> None:
        try:
            if not self.path.exists():
                return
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.ai_channels = {int(x) for x in raw.get("ai_channels", [])}
            self.blocked = {int(x) for x in raw.get("blocked", [])}
            self.personas = {
                int(k): str(v)
                for k, v in raw.get("personas", {}).items()
                if str(v) in PERSONAS
            }
            log.info(
                "Yaddaş faylı oxundu: %d kanal, %d bloklanan, %d persona",
                len(self.ai_channels),
                len(self.blocked),
                len(self.personas),
            )
        except (OSError, ValueError, TypeError):
            log.exception("Yaddaş faylı oxunmadı, boş başlanılır")

    def save(self) -> None:
        data = {
            "ai_channels": sorted(self.ai_channels),
            "blocked": sorted(self.blocked),
            "personas": {str(k): v for k, v in self.personas.items()},
        }
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            log.warning("Yaddaş faylı yazıla bilmədi (disk müvəqqəti ola bilər)")


# =====================================================================
# 4. SÜRƏT LİMİTİ
# =====================================================================
class RateLimiter:
    """İstifadəçi başına: sorğular arası fasilə + dəqiqədə maksimum sorğu."""

    def __init__(self, cooldown: float, per_minute: int) -> None:
        self.cooldown = cooldown
        self.per_minute = per_minute
        self._last: Dict[int, float] = {}
        self._hits: Dict[int, Deque[float]] = defaultdict(deque)

    def check(self, user_id: int, now: Optional[float] = None) -> float:
        """Gözləmə müddətini (san) qaytarır. 0 olarsa, icazə verilir və sorğu qeyd olunur."""
        now = time.monotonic() if now is None else now

        last = self._last.get(user_id)
        if last is not None and now - last < self.cooldown:
            return self.cooldown - (now - last)

        hits = self._hits[user_id]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return 60 - (now - hits[0])

        hits.append(now)
        self._last[user_id] = now
        return 0.0

    def cleanup(self, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        for uid in [u for u, t in self._last.items() if now - t > 300]:
            self._last.pop(uid, None)
            self._hits.pop(uid, None)


# =====================================================================
# 5. SÖHBƏT YADDAŞI
# =====================================================================
@dataclass
class Turn:
    role: str  # "user" və ya "model"
    text: str
    ts: float


class Memory:
    """(kanal_id, istifadəçi_id) üzrə qısa söhbət tarixçəsi. Vaxtı keçənlər silinir."""

    MAX_TURN_CHARS = 2000

    def __init__(self, max_turns: int, ttl: int) -> None:
        self.max_turns = max_turns
        self.ttl = ttl
        self._data: Dict[Tuple[int, int], Deque[Turn]] = {}

    def _prune(self, key: Tuple[int, int], now: float) -> Optional[Deque[Turn]]:
        turns = self._data.get(key)
        if turns is None:
            return None
        while turns and now - turns[0].ts > self.ttl:
            turns.popleft()
        if not turns:
            self._data.pop(key, None)
            return None
        return turns

    def add(self, key: Tuple[int, int], role: str, text: str) -> None:
        now = time.time()
        turns = self._prune(key, now)
        if turns is None:
            turns = deque(maxlen=self.max_turns)
            self._data[key] = turns
        turns.append(Turn(role, text[: self.MAX_TURN_CHARS], now))

    def contents(self, key: Tuple[int, int]) -> List[types.Content]:
        turns = self._prune(key, time.time())
        if not turns:
            return []
        return [types.Content(role=t.role, parts=[types.Part(text=t.text)]) for t in turns]

    def clear(self, key: Tuple[int, int]) -> int:
        turns = self._data.pop(key, None)
        return len(turns) if turns else 0

    def clear_channel(self, channel_id: int) -> int:
        keys = [k for k in self._data if k[0] == channel_id]
        return sum(self.clear(k) for k in keys)

    def clear_user(self, user_id: int) -> int:
        keys = [k for k in self._data if k[1] == user_id]
        return sum(self.clear(k) for k in keys)

    def purge(self) -> None:
        now = time.time()
        for key in list(self._data):
            self._prune(key, now)

    @property
    def conversations(self) -> int:
        return len(self._data)

    @property
    def total_turns(self) -> int:
        return sum(len(t) for t in self._data.values())


# =====================================================================
# 6. KÖMƏKÇİ FUNKSİYALAR
# =====================================================================
def strip_bot_mention(content: str, bot_id: int) -> str:
    """Mesajdan botun mention-unu silir."""
    return re.sub(rf"<@!?{bot_id}>", "", content).strip()


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days} gün")
    if hours:
        parts.append(f"{hours} saat")
    if minutes:
        parts.append(f"{minutes} dəq")
    if secs or not parts:
        parts.append(f"{secs} san")
    return " ".join(parts)


def split_message(text: str, limit: int = DISCORD_LIMIT) -> List[str]:
    """Uzun mətni Discord limitinə görə bölür, kod bloklarını (```) qoruyur."""
    text = text.strip()
    if not text:
        return []
    chunks: List[str] = []
    reopen = False
    while text:
        if len(text) <= limit:
            piece, text = text, ""
        else:
            cut = text.rfind("\n", 0, limit)
            if cut < limit // 2:
                cut = text.rfind(" ", 0, limit)
            if cut < limit // 2:
                cut = limit
            piece, rest = text[:cut], text[cut:]
            text = rest[1:] if rest[:1] in ("\n", " ") else rest
        if reopen:
            piece = "```\n" + piece
        if piece.count("```") % 2 == 1:
            piece += "\n```"
            reopen = True
        else:
            reopen = False
        if piece.strip():
            chunks.append(piece)
    return chunks


def make_embed(title: str, description: str = "", color: Optional[discord.Color] = None) -> discord.Embed:
    return discord.Embed(
        title=title,
        description=description,
        color=color or discord.Color.blurple(),
        timestamp=datetime.now(timezone.utc),
    )


# =====================================================================
# 7. GEMINI XİDMƏTİ
# =====================================================================
class AIError(Exception):
    """İstifadəçiyə göstərilə bilən AI xətası."""

    def __init__(self, user_message: str, detail: str = "") -> None:
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.detail = detail


@dataclass
class GenResult:
    text: str
    model: str
    seconds: float


RETRYABLE_CODES = {429, 500, 502, 503, 504}

MSG_AUTH = "Gemini API açarı səhvdir və ya icazəsi yoxdur. Bot sahibi GEMINI_API_KEY-i yoxlamalıdır."
MSG_MODEL = "Gemini modeli tapılmadı və ya dəstəklənmir. Bot sahibi GEMINI_MODEL-i yeniləməlidir."
MSG_LIMIT = "Gemini limiti müvəqqəti dolub. Bir az sonra yenidən yaz."
MSG_TIMEOUT = "Gemini çox gec cavab verdi. Bir az sonra yenidən yaz."
MSG_EMPTY = "Bu mesaja cavab hazırlaya bilmədim. Sualı başqa cür yazıb yenidən cəhd et."
MSG_GENERIC = "Gemini ilə əlaqədə xəta baş verdi. Bir az sonra yenidən cəhd et."


class GeminiService:
    """Gemini çağırışları: təkrar cəhd, ehtiyat modellər və xəta təsnifatı."""

    def __init__(self, api_key: str, model: str, fallbacks: Tuple[str, ...], timeout: int) -> None:
        self.client = genai.Client(api_key=api_key)
        self.primary = model
        self.fallbacks: List[str] = [m for m in fallbacks if m and m != model]
        self.timeout = timeout
        self.usage: Counter = Counter()
        self.errors = 0
        self.last_error = ""

    @property
    def models(self) -> List[str]:
        return [self.primary, *self.fallbacks]

    def set_model(self, name: str) -> None:
        self.primary = name
        self.fallbacks = [m for m in self.fallbacks if m != name]

    async def _call(self, model: str, contents: List[types.Content], system_prompt: str, temperature: float) -> str:
        response = await asyncio.wait_for(
            self.client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            ),
            timeout=self.timeout,
        )
        try:
            return (response.text or "").strip()
        except Exception:  # təhlükəsizlik bloku və s. halında .text xəta verə bilər
            return ""

    @staticmethod
    def _is_key_problem(code: Optional[int], message: str) -> bool:
        if code in (401, 403):
            return True
        normalized = message.lower().replace("_", " ")
        return code == 400 and "api key" in normalized

    @staticmethod
    def _friendly(code: Optional[int], timed_out: bool, empty: bool) -> str:
        if code == 429:
            return MSG_LIMIT
        if code == 404:
            return MSG_MODEL
        if timed_out:
            return MSG_TIMEOUT
        if empty:
            return MSG_EMPTY
        return MSG_GENERIC

    async def generate(
        self,
        contents: List[types.Content],
        system_prompt: str,
        temperature: float = 0.8,
    ) -> GenResult:
        started = time.monotonic()
        last_code: Optional[int] = None
        timed_out = False
        empty = False
        detail = ""

        for model in self.models:
            for attempt in (1, 2):
                try:
                    text = await self._call(model, contents, system_prompt, temperature)
                except asyncio.TimeoutError:
                    timed_out = True
                    detail = f"{model}: timeout"
                    log.warning("Gemini timeout (%s)", model)
                    break  # növbəti modelə keç
                except genai_errors.APIError as exc:
                    last_code = getattr(exc, "code", None)
                    message = str(getattr(exc, "message", exc))
                    detail = f"{model}: {last_code} {message[:200]}"
                    log.warning("Gemini API xətası: %s", detail)
                    if self._is_key_problem(last_code, message):
                        self.errors += 1
                        self.last_error = detail
                        raise AIError(MSG_AUTH, detail)
                    if last_code in RETRYABLE_CODES and attempt == 1:
                        await asyncio.sleep(1.5 + random.random())
                        continue  # eyni modeli bir dəfə təkrar yoxla
                    break
                except Exception as exc:
                    detail = f"{model}: {type(exc).__name__}: {exc}"
                    log.exception("Gözlənilməz Gemini xətası (%s)", model)
                    break
                else:
                    if not text:
                        empty = True
                        detail = f"{model}: boş cavab"
                        break
                    self.usage[model] += 1
                    return GenResult(text=text, model=model, seconds=time.monotonic() - started)

        self.errors += 1
        self.last_error = detail
        raise AIError(self._friendly(last_code, timed_out, empty), detail)


# =====================================================================
# 8. AI MESAJ İDARƏÇİSİ
# =====================================================================
async def send_long(message: discord.Message, text: str) -> None:
    """Cavabı hissələrə bölüb göndərir (ilk hissə reply olaraq)."""
    chunks = split_message(text)
    if not chunks:
        return
    try:
        await message.reply(chunks[0], mention_author=False)
        for chunk in chunks[1:]:
            await message.channel.send(chunk)
    except discord.Forbidden:
        log.warning("Kanalda mesaj göndərmə icazəsi yoxdur: %s", message.channel.id)
    except discord.HTTPException:
        log.exception("Cavab göndərilə bilmədi")


class AIHandler:
    """Mesajın AI-yə göndərilib-göndərilməməsini və cavabın qaytarılmasını idarə edir."""

    def __init__(self, bot: "AIBot") -> None:
        self.bot = bot
        self._locks: Dict[Tuple[int, int], asyncio.Lock] = defaultdict(asyncio.Lock)

    # ---- qərar mərhələsi -------------------------------------------
    def persona_prompt(self, channel_id: int) -> str:
        key = self.bot.store.personas.get(channel_id, DEFAULT_PERSONA)
        return PERSONAS.get(key, PERSONAS[DEFAULT_PERSONA]).prompt

    def is_ai_channel(self, channel_id: int) -> bool:
        return channel_id in self.bot.cfg.ai_channel_ids or channel_id in self.bot.store.ai_channels

    def should_reply(self, message: discord.Message) -> bool:
        if isinstance(message.channel, discord.DMChannel):
            return True
        if self.bot.user in message.mentions:
            return True
        if self.is_ai_channel(message.channel.id):
            return True
        ref = message.reference
        if ref is not None and isinstance(ref.resolved, discord.Message):
            return ref.resolved.author.id == self.bot.user.id
        return False

    # ---- əsas axın ---------------------------------------------------
    async def handle(self, message: discord.Message) -> None:
        if not self.should_reply(message):
            return
        text = strip_bot_mention(message.content, self.bot.user.id)
        if not text:
            await message.reply("Bəli? Nə deyirsən? 🙂", mention_author=False)
            return
        await self.respond(message, text)

    async def respond(self, message: discord.Message, text: str) -> None:
        """Mətni Gemini-yə göndərib cavabı yazır (yaddaş və limitlərlə)."""
        cfg = self.bot.cfg
        if len(text) > cfg.max_input_chars:
            await message.reply(
                f"Mesaj çox uzundur (maksimum {cfg.max_input_chars} simvol).",
                mention_author=False,
            )
            return

        wait = self.bot.limiter.check(message.author.id)
        if wait > 0:
            await message.reply(
                f"Bir az yavaş 🙂 {max(1, round(wait))} saniyə sonra yenidən yaz.",
                mention_author=False,
                delete_after=6,
            )
            return

        key = (message.channel.id, message.author.id)
        async with self._locks[key]:
            try:
                async with message.channel.typing():
                    result = await self.ask(key, text, self.persona_prompt(message.channel.id))
            except AIError as exc:
                await message.reply(exc.user_message, mention_author=False)
                return
        await send_long(message, result.text)

    async def ask(self, key: Tuple[int, int], text: str, system_prompt: str) -> GenResult:
        """Yaddaşlı söhbət sorğusu."""
        memory = self.bot.memory
        contents = memory.contents(key) + [types.Content(role="user", parts=[types.Part(text=text)])]
        self.bot.stats["ai_requests"] += 1
        try:
            result = await self.bot.ai.generate(contents, system_prompt)
        except AIError:
            self.bot.stats["ai_errors"] += 1
            raise
        memory.add(key, "user", text)
        memory.add(key, "model", result.text)
        return result

    async def one_shot(self, text: str, system_prompt: str, temperature: float = 0.4) -> GenResult:
        """Yaddaşsız birdəfəlik sorğu (xülasə, tərcümə və s.)."""
        contents = [types.Content(role="user", parts=[types.Part(text=text)])]
        self.bot.stats["ai_requests"] += 1
        try:
            return await self.bot.ai.generate(contents, system_prompt, temperature)
        except AIError:
            self.bot.stats["ai_errors"] += 1
            raise


# =====================================================================
# 9. ƏMRLƏR (COG-LAR)
# =====================================================================
class GeneralCog(commands.Cog, name="Əsas"):
    """Ümumi məlumat əmrləri."""

    def __init__(self, bot: "AIBot") -> None:
        self.bot = bot

    @commands.command(name="ping", help="Pong! və gecikməni göstərir")
    async def ping(self, ctx: commands.Context) -> None:
        started = time.perf_counter()
        sent = await ctx.send("Pong! 🏓")
        api_ms = round((time.perf_counter() - started) * 1000)
        ws_ms = round(self.bot.latency * 1000)
        await sent.edit(content=f"Pong! 🏓 Gateway: **{ws_ms} ms** · Cavab: **{api_ms} ms**")

    @commands.command(name="help", aliases=["komek"], help="Əmr siyahısını göstərir")
    async def help_command(self, ctx: commands.Context) -> None:
        prefix = self.bot.cfg.prefix
        embed = make_embed(
            "Kömək",
            "Söhbət üçün botu **@mention** et, mesajına **reply** yaz və ya **DM** göndər. "
            f"Əmr prefiksi: `{prefix}`",
        )
        for cog_name, cog in self.bot.cogs.items():
            lines = []
            for cmd in cog.get_commands():
                if cmd.hidden:
                    continue
                usage = f"{prefix}{cmd.name} {cmd.signature}".strip()
                lines.append(f"`{usage}` - {cmd.help or ''}")
            if lines:
                embed.add_field(name=cog_name, value=truncate("\n".join(lines), 1024), inline=False)
        await ctx.send(embed=embed)

    @commands.command(name="info", help="Server və istifadəçi haqqında məlumat")
    async def info(self, ctx: commands.Context, member: Optional[discord.Member] = None) -> None:
        target = member or ctx.author
        embed = make_embed("Məlumat", color=discord.Color.green())

        user_lines = [
            f"Ad: {target}",
            f"Ekran adı: {target.display_name}",
            f"ID: `{target.id}`",
            f"Hesab yaradılıb: {discord.utils.format_dt(target.created_at, style='D')}",
        ]
        if ctx.guild and isinstance(target, discord.Member):
            if target.joined_at:
                user_lines.append(f"Serverə qoşulub: {discord.utils.format_dt(target.joined_at, style='D')}")
            user_lines.append(f"Rol sayı: {max(0, len(target.roles) - 1)}")
            if target.top_role and not target.top_role.is_default():
                user_lines.append(f"Ən yüksək rol: {target.top_role.name}")
        embed.add_field(name="İstifadəçi", value="\n".join(user_lines), inline=False)
        embed.set_thumbnail(url=target.display_avatar.url)

        guild = ctx.guild
        if guild:
            server_lines = [
                f"Ad: {guild.name}",
                f"ID: `{guild.id}`",
                f"Üzv sayı: {guild.member_count}",
                f"Sahibi: <@{guild.owner_id}>",
                f"Yaradılıb: {discord.utils.format_dt(guild.created_at, style='D')}",
                f"Mətn kanalları: {len(guild.text_channels)} · Səs kanalları: {len(guild.voice_channels)}",
                f"Rollar: {len(guild.roles)} · Emojilər: {len(guild.emojis)}",
                f"Boost: {guild.premium_subscription_count}",
            ]
            embed.add_field(name="Server", value="\n".join(server_lines), inline=False)
        else:
            embed.add_field(name="Server", value="DM-də server məlumatı yoxdur.", inline=False)
        await ctx.send(embed=embed)

    @commands.command(name="stats", help="Botun statistikası")
    async def stats(self, ctx: commands.Context) -> None:
        bot = self.bot
        usage = ", ".join(f"{m}: {n}" for m, n in bot.ai.usage.most_common()) or "hələ yoxdur"
        embed = make_embed("Bot statistikası", color=discord.Color.gold())
        embed.add_field(name="İş vaxtı", value=format_duration(time.time() - bot.started_at), inline=True)
        embed.add_field(name="Gecikmə", value=f"{round(bot.latency * 1000)} ms", inline=True)
        embed.add_field(name="Serverlər", value=str(len(bot.guilds)), inline=True)
        embed.add_field(name="Əsas model", value=f"`{bot.ai.primary}`", inline=True)
        embed.add_field(name="AI sorğuları", value=str(bot.stats["ai_requests"]), inline=True)
        embed.add_field(name="AI xətaları", value=str(bot.ai.errors), inline=True)
        embed.add_field(name="Model istifadəsi", value=truncate(usage, 1000), inline=False)
        embed.add_field(
            name="Yaddaş",
            value=f"{bot.memory.conversations} söhbət · {bot.memory.total_turns} mesaj",
            inline=False,
        )
        await ctx.send(embed=embed)

    @commands.command(name="uptime", help="Bot nə qədərdir işləyir")
    async def uptime(self, ctx: commands.Context) -> None:
        await ctx.send(f"⏱️ İş vaxtı: **{format_duration(time.time() - self.bot.started_at)}**")


class FunCog(commands.Cog, name="Əyləncə"):
    """Kiçik əyləncə və köməkçi əmrlər."""

    DICE_RE = re.compile(r"^(\d{1,2})?d(\d{1,4})$", re.IGNORECASE)

    def __init__(self, bot: "AIBot") -> None:
        self.bot = bot

    @commands.command(name="roll", help="Zər atır: roll 2d6 və ya roll 100")
    async def roll(self, ctx: commands.Context, spec: str = "d6") -> None:
        spec = spec.strip().lower()
        if spec.isdigit():
            sides = int(spec)
            if not 2 <= sides <= 10000:
                await ctx.send("Ədəd 2 ilə 10000 arasında olmalıdır.")
                return
            await ctx.send(f"🎲 1-{sides}: **{random.randint(1, sides)}**")
            return
        match = self.DICE_RE.match(spec)
        if not match:
            await ctx.send("Format: `roll 2d6` və ya `roll 100`.")
            return
        count = int(match.group(1) or 1)
        sides = int(match.group(2))
        if not (1 <= count <= 20 and 2 <= sides <= 1000):
            await ctx.send("Zər sayı 1-20, üz sayı 2-1000 arasında olmalıdır.")
            return
        rolls = [random.randint(1, sides) for _ in range(count)]
        await ctx.send(f"🎲 {spec}: {', '.join(map(str, rolls))} → cəmi **{sum(rolls)}**")

    @commands.command(name="choose", help="Seçim edir: choose pizza | burger | sushi")
    async def choose(self, ctx: commands.Context, *, options: str) -> None:
        parts = [p.strip() for p in re.split(r"[|,]", options) if p.strip()]
        if len(parts) < 2:
            await ctx.send("Ən azı iki seçim yaz, məsələn: `choose çay | qəhvə`.")
            return
        await ctx.send(f"🤔 Mənim seçimim: **{random.choice(parts)}**")

    @commands.command(name="coinflip", aliases=["flip"], help="Qəpik atır")
    async def coinflip(self, ctx: commands.Context) -> None:
        await ctx.send(f"🪙 **{random.choice(['Şir', 'Xət'])}**")

    @commands.command(name="avatar", help="İstifadəçinin profil şəklini göstərir")
    async def avatar(self, ctx: commands.Context, member: Optional[discord.Member] = None) -> None:
        target = member or ctx.author
        embed = make_embed(f"{target.display_name} - avatar")
        embed.set_image(url=target.display_avatar.url)
        await ctx.send(embed=embed)


class AICog(commands.Cog, name="Süni intellekt"):
    """Gemini ilə işləyən əmrlər."""

    def __init__(self, bot: "AIBot") -> None:
        self.bot = bot

    @commands.command(name="ask", help="Gemini-yə sual ver (mention əvəzinə)")
    async def ask(self, ctx: commands.Context, *, question: str) -> None:
        await self.bot.handler.respond(ctx.message, question)

    @commands.command(name="reset", help="Sənin bu kanaldakı söhbət tarixçəni təmizləyir")
    async def reset(self, ctx: commands.Context) -> None:
        removed = self.bot.memory.clear((ctx.channel.id, ctx.author.id))
        await ctx.send(f"Söhbət tarixçəsi təmizləndi ✅ ({removed} mesaj)")

    @commands.command(name="persona", help="Kanalın şəxsiyyətini göstərir və ya dəyişir")
    async def persona(self, ctx: commands.Context, name: Optional[str] = None) -> None:
        store = self.bot.store
        current = store.personas.get(ctx.channel.id, DEFAULT_PERSONA)
        if name is None:
            lines = [
                f"{'➡️' if key == current else '▫️'} `{key}` - {p.title}"
                for key, p in PERSONAS.items()
            ]
            await ctx.send(
                "**Şəxsiyyətlər:**\n" + "\n".join(lines)
                + f"\nDəyişmək üçün: `{self.bot.cfg.prefix}persona ad`"
            )
            return

        key = name.lower()
        if key not in PERSONAS:
            await ctx.send(f"Belə şəxsiyyət yoxdur. Seçimlər: {', '.join(f'`{k}`' for k in PERSONAS)}")
            return
        if ctx.guild and not ctx.author.guild_permissions.manage_channels:
            await ctx.send("Kanalın şəxsiyyətini dəyişmək üçün **Kanalları idarə et** icazəsi lazımdır.")
            return
        store.personas[ctx.channel.id] = key
        store.save()
        self.bot.memory.clear_channel(ctx.channel.id)
        await ctx.send(f"Bu kanalın şəxsiyyəti: **{PERSONAS[key].title}** ✅")

    @commands.command(name="summarize", aliases=["xulase"], help="Son mesajların xülasəsi (5-100)")
    async def summarize(self, ctx: commands.Context, count: int = 30) -> None:
        count = max(5, min(count, 100))
        wait = self.bot.limiter.check(ctx.author.id)
        if wait > 0:
            await ctx.send(f"Bir az gözlə ({max(1, round(wait))} san).", delete_after=6)
            return

        lines: List[str] = []
        async for msg in ctx.channel.history(limit=count, before=ctx.message):
            content = msg.clean_content.strip()
            if msg.author.bot or not content:
                continue
            lines.append(f"{msg.author.display_name}: {content}")
        lines.reverse()
        if len(lines) < 3:
            await ctx.send("Xülasə üçün kifayət qədər mesaj yoxdur.")
            return

        transcript = truncate("\n".join(lines), 12000)
        try:
            async with ctx.typing():
                result = await self.bot.handler.one_shot(transcript, SUMMARY_PROMPT, 0.3)
        except AIError as exc:
            await ctx.send(exc.user_message)
            return
        await send_long(ctx.message, f"**Son {len(lines)} mesajın xülasəsi:**\n{result.text}")

    @commands.command(name="translate", aliases=["tercume"], help="Tərcümə: translate en Salam dünya")
    async def translate(self, ctx: commands.Context, language: str, *, text: str) -> None:
        if len(text) > self.bot.cfg.max_input_chars:
            await ctx.send(f"Mətn çox uzundur (maksimum {self.bot.cfg.max_input_chars} simvol).")
            return
        wait = self.bot.limiter.check(ctx.author.id)
        if wait > 0:
            await ctx.send(f"Bir az gözlə ({max(1, round(wait))} san).", delete_after=6)
            return
        prompt = f"Bu mətni '{language}' dilinə tərcümə et:\n\n{text}"
        try:
            async with ctx.typing():
                result = await self.bot.handler.one_shot(prompt, TRANSLATE_PROMPT, 0.2)
        except AIError as exc:
            await ctx.send(exc.user_message)
            return
        await send_long(ctx.message, result.text)


class AdminCog(commands.Cog, name="İdarəetmə"):
    """Server adminləri və bot sahibi üçün əmrlər."""

    def __init__(self, bot: "AIBot") -> None:
        self.bot = bot

    @commands.command(name="setchannel", help="Bu kanalı AI kanalı edir (mention lazım olmur)")
    @commands.guild_only()
    @commands.has_guild_permissions(manage_guild=True)
    async def setchannel(self, ctx: commands.Context) -> None:
        self.bot.store.ai_channels.add(ctx.channel.id)
        self.bot.store.save()
        await ctx.send("Bu kanal AI kanalı oldu ✅ Artıq hər mesaja cavab verəcəyəm.")

    @commands.command(name="unsetchannel", help="Bu kanalı AI kanalı siyahısından çıxarır")
    @commands.guild_only()
    @commands.has_guild_permissions(manage_guild=True)
    async def unsetchannel(self, ctx: commands.Context) -> None:
        if ctx.channel.id in self.bot.cfg.ai_channel_ids:
            await ctx.send("Bu kanal mühit dəyişənində (AI_CHANNEL_ID) təyin olunub, oradan silinməlidir.")
            return
        self.bot.store.ai_channels.discard(ctx.channel.id)
        self.bot.store.save()
        await ctx.send("Bu kanal AI kanalı siyahısından çıxarıldı ✅")

    @commands.command(name="aichannels", help="AI kanallarının siyahısı")
    @commands.guild_only()
    async def aichannels(self, ctx: commands.Context) -> None:
        ids = set(self.bot.store.ai_channels) | set(self.bot.cfg.ai_channel_ids)
        mine = [cid for cid in ids if ctx.guild.get_channel(cid)]
        if not mine:
            await ctx.send("Bu serverdə AI kanalı təyin olunmayıb.")
            return
        await ctx.send("AI kanalları: " + ", ".join(f"<#{cid}>" for cid in mine))

    @commands.command(name="model", hidden=True, help="Modeli göstərir və ya dəyişir (sahib)")
    @commands.is_owner()
    async def model(self, ctx: commands.Context, name: Optional[str] = None) -> None:
        ai = self.bot.ai
        if name is None:
            await ctx.send(f"Əsas model: `{ai.primary}`\nEhtiyat: {', '.join(f'`{m}`' for m in ai.fallbacks) or 'yoxdur'}")
            return
        ai.set_model(name.strip())
        await ctx.send(f"Əsas model dəyişdi: `{ai.primary}` (yenidən başlayanda GEMINI_MODEL-ə qayıdır)")

    @commands.command(name="block", hidden=True, help="İstifadəçini bloklayır (sahib)")
    @commands.is_owner()
    async def block(self, ctx: commands.Context, user: discord.User) -> None:
        self.bot.store.blocked.add(user.id)
        self.bot.store.save()
        self.bot.memory.clear_user(user.id)
        await ctx.send(f"{user} bloklandı.")

    @commands.command(name="unblock", hidden=True, help="Bloku açır (sahib)")
    @commands.is_owner()
    async def unblock(self, ctx: commands.Context, user: discord.User) -> None:
        self.bot.store.blocked.discard(user.id)
        self.bot.store.save()
        await ctx.send(f"{user} blokdan çıxarıldı.")


# =====================================================================
# 10. BOT SINFİ
# =====================================================================
class AIBot(commands.Bot):
    def __init__(self, cfg: Config) -> None:
        intents = discord.Intents.default()
        intents.message_content = True  # Developer Portal-da da aktiv olmalıdır

        super().__init__(
            command_prefix=cfg.prefix,
            intents=intents,
            help_command=None,
            owner_ids=set(cfg.owner_ids) or None,
            allowed_mentions=discord.AllowedMentions.none(),  # AI təsadüfən pinq atmasın
        )
        self.cfg = cfg
        self.started_at = time.time()
        self.stats: Counter = Counter()
        self.store = Store(cfg.data_file)
        self.memory = Memory(cfg.max_history_turns, cfg.history_ttl)
        self.limiter = RateLimiter(cfg.cooldown_seconds, cfg.per_minute_limit)
        self.ai = GeminiService(cfg.gemini_api_key, cfg.model, cfg.fallback_models, cfg.request_timeout)
        self.handler = AIHandler(self)
        self._runner: Optional[web.AppRunner] = None

    # ---- başlanğıc / bitmə ------------------------------------------
    async def setup_hook(self) -> None:
        self.store.load()
        for cog in (GeneralCog(self), FunCog(self), AICog(self), AdminCog(self)):
            await self.add_cog(cog)
        await self._start_web()
        self.maintenance.start()
        self.rotate_status.start()
        if self.cfg.keep_alive and self.cfg.external_url:
            self.keep_alive_ping.start()
            log.info("Keep-alive aktivdir: %s", self.cfg.external_url)

    async def close(self) -> None:
        for loop in (self.maintenance, self.rotate_status, self.keep_alive_ping):
            if loop.is_running():
                loop.cancel()
        if self._runner is not None:
            await self._runner.cleanup()
        self.store.save()
        await super().close()

    # ---- Render üçün veb server -------------------------------------
    async def _start_web(self) -> None:
        app = web.Application()
        app.router.add_get("/", self._web_root)
        app.router.add_get("/health", self._web_health)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, "0.0.0.0", self.cfg.port).start()
        log.info("Health server %s portunda işləyir", self.cfg.port)

    async def _web_root(self, _request: web.Request) -> web.Response:
        return web.Response(text="Bot isleyir")

    async def _web_health(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok" if self.is_ready() else "starting",
                "uptime_seconds": int(time.time() - self.started_at),
                "guilds": len(self.guilds),
                "model": self.ai.primary,
            }
        )

    # ---- dövri tapşırıqlar -------------------------------------------
    @tasks.loop(minutes=10)
    async def maintenance(self) -> None:
        self.memory.purge()
        self.limiter.cleanup()

    @tasks.loop(minutes=5)
    async def rotate_status(self) -> None:
        options = [
            f"{self.cfg.prefix}help",
            "@mention et və yaz",
            f"{len(self.guilds)} server",
        ]
        try:
            await self.change_presence(activity=discord.Game(name=random.choice(options)))
        except Exception:
            log.debug("Status dəyişmədi", exc_info=True)

    @tasks.loop(minutes=10)
    async def keep_alive_ping(self) -> None:
        url = self.cfg.external_url.rstrip("/") + "/health"
        try:
            timeout = aiohttp.ClientTimeout(total=15)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as resp:
                    log.debug("Keep-alive: %s", resp.status)
        except Exception:
            log.debug("Keep-alive ping alınmadı", exc_info=True)

    @maintenance.before_loop
    @rotate_status.before_loop
    @keep_alive_ping.before_loop
    async def _wait_ready(self) -> None:
        await self.wait_until_ready()

    # ---- hadisələr -----------------------------------------------------
    async def on_ready(self) -> None:
        log.info(
            "Bot işə düşdü: %s (ID: %s) | Serverlər: %d | Model: %s",
            self.user, self.user.id, len(self.guilds), self.ai.primary,
        )

    async def on_guild_join(self, guild: discord.Guild) -> None:
        log.info("Yeni serverə qoşuldu: %s (%s)", guild.name, guild.id)

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        self.stats["messages_seen"] += 1

        if message.author.id in self.store.blocked and not await self.is_owner(message.author):
            return

        ctx = await self.get_context(message)
        if ctx.valid:
            await self.invoke(ctx)
            return
        try:
            await self.handler.handle(message)
        except Exception:
            log.exception("Mesaj işlənərkən gözlənilməz xəta")

    async def on_command_completion(self, ctx: commands.Context) -> None:
        self.stats["commands_run"] += 1

    async def on_command_error(self, ctx: commands.Context, error: commands.CommandError) -> None:
        prefix = self.cfg.prefix
        if isinstance(error, commands.CommandNotFound):
            return
        if isinstance(error, commands.MissingRequiredArgument):
            usage = f"{prefix}{ctx.command.name} {ctx.command.signature}".strip()
            await ctx.send(f"Çatışmayan arqument: `{error.param.name}`. İstifadə: `{usage}`")
        elif isinstance(error, commands.UserInputError):
            await ctx.send("Arqument düzgün deyil. Nümunə üçün `" + prefix + "help` yaz.")
        elif isinstance(error, commands.MissingPermissions):
            await ctx.send("Bu əmr üçün icazən yoxdur.")
        elif isinstance(error, commands.NotOwner):
            await ctx.send("Bu əmr yalnız bot sahibi üçündür.")
        elif isinstance(error, commands.NoPrivateMessage):
            await ctx.send("Bu əmr yalnız serverdə işləyir.")
        elif isinstance(error, commands.CommandOnCooldown):
            await ctx.send(f"Bir az gözlə ({error.retry_after:.0f} san).", delete_after=6)
        elif isinstance(error, commands.CheckFailure):
            await ctx.send("Bu əmri burada istifadə etmək olmaz.")
        else:
            log.error("Əmr xətası (%s)", ctx.command, exc_info=error)
            await ctx.send("Əmr icra olunarkən xəta baş verdi.")


# =====================================================================
# 11. GİRİŞ NÖQTƏSİ
# =====================================================================
def main() -> None:
    cfg = Config.from_env()
    setup_logging(cfg.log_level)

    missing = cfg.missing()
    if missing:
        raise SystemExit(f"XƏTA: bu mühit dəyişənləri təyin olunmayıb: {', '.join(missing)}")

    bot = AIBot(cfg)
    bot.run(cfg.discord_token, log_handler=None)


import asyncio
import json
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import discord
from discord.ext import commands, tasks

DATA = Path("features_data.json")
TZ = ZoneInfo("Asia/Baku")
DEFAULT_HOLIDAYS = {
    "20-03": "Novruz bayramı 🌱",
    "21-03": "Novruz bayramı 🌱",
    "28-05": "Müstəqillik Günü 🇦🇿",
    "15-06": "Milli Qurtuluş Günü",
    "26-06": "Silahlı Qüvvələr Günü",
    "08-11": "Zəfər Günü 🇦🇿",
    "09-11": "Bayraq Günü 🇦🇿",
    "31-12": "Dünya Azərbaycanlılarının Həmrəyliyi Günü",
    "20-01": "Ümumxalq Hüzn Günü",
}

def load_data():
    try:
        return json.loads(DATA.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"guilds": {}, "coins": {}, "last_holiday": {}}

def save_data(data):
    try:
        DATA.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass

class ExtraFeatures(commands.Cog):
    def __init__(self, bot):
        self.bot = bot
        self.data = load_data()
        self.pending_duels = {}
        self.holiday_loop.start()

    def conf(self, guild_id):
        return self.data.setdefault("guilds", {}).setdefault(str(guild_id), {})

    def coins(self, user_id):
        return self.data.setdefault("coins", {}).setdefault(str(user_id), 100)

    def set_coins(self, user_id, amount):
        self.data.setdefault("coins", {})[str(user_id)] = max(0, int(amount))
        save_data(self.data)

    def cog_unload(self):
        self.holiday_loop.cancel()

    # Moderasiya
    @commands.command(name="ban")
    @commands.guild_only()
    @commands.has_guild_permissions(ban_members=True)
    async def ban(self, ctx, member: discord.Member, *, reason="Səbəb göstərilməyib"):
        if member == ctx.author or member == self.bot.user:
            return await ctx.send("Bu istifadəçini banlamaq olmaz.")
        await member.ban(reason=f"{ctx.author}: {reason}")
        await ctx.send(f"🔨 {member} banlandı. Səbəb: {reason}")

    @commands.command(name="kick")
    @commands.guild_only()
    @commands.has_guild_permissions(kick_members=True)
    async def kick(self, ctx, member: discord.Member, *, reason="Səbəb göstərilməyib"):
        if member == ctx.author or member == self.bot.user:
            return await ctx.send("Bu istifadəçini kick etmək olmaz.")
        await member.kick(reason=f"{ctx.author}: {reason}")
        await ctx.send(f"👢 {member} serverdən atıldı. Səbəb: {reason}")

    @commands.command(name="mute")
    @commands.guild_only()
    @commands.has_guild_permissions(moderate_members=True)
    async def mute(self, ctx, member: discord.Member, minutes: int = 10, *, reason="Səbəb göstərilməyib"):
        if not 1 <= minutes <= 40320:
            return await ctx.send("Müddət 1-40320 dəqiqə olmalıdır.")
        await member.timeout(discord.utils.utcnow() + timedelta(minutes=minutes), reason=reason)
        await ctx.send(f"🔇 {member.mention} {minutes} dəqiqə susduruldu.")

    @commands.command(name="unmute")
    @commands.guild_only()
    @commands.has_guild_permissions(moderate_members=True)
    async def unmute(self, ctx, member: discord.Member):
        await member.timeout(None, reason=f"{ctx.author} tərəfindən açıldı")
        await ctx.send(f"🔊 {member.mention} mute götürüldü.")

    # Owo tipli virtual qəpiklər
    @commands.command(name="bal", aliases=["balance", "pul"])
    async def balance(self, ctx, member: discord.User = None):
        user = member or ctx.author
        await ctx.send(f"💰 {user.mention}: **{self.coins(user.id)}** qəpik")

    @commands.command(name="daily")
    @commands.cooldown(1, 86400, commands.BucketType.user)
    async def daily(self, ctx):
        amount = random.randint(100, 250)
        self.set_coins(ctx.author.id, self.coins(ctx.author.id) + amount)
        await ctx.send(f"🎁 Gündəlik bonus: **+{amount}** qəpik!")

    @commands.command(name="work")
    @commands.cooldown(1, 1800, commands.BucketType.user)
    async def work(self, ctx):
        amount = random.randint(20, 100)
        self.set_coins(ctx.author.id, self.coins(ctx.author.id) + amount)
        await ctx.send(f"🧰 İşlədin və **{amount}** qəpik qazandın.")

    @commands.command(name="gamble", aliases=["owo"])
    async def gamble(self, ctx, amount: int):
        if amount < 1 or amount > 100000:
            return await ctx.send("Məbləğ 1-100000 arası olmalıdır.")
        current = self.coins(ctx.author.id)
        if current < amount:
            return await ctx.send("Kifayət qədər qəpiyin yoxdur.")
        if random.random() < 0.48:
            self.set_coins(ctx.author.id, current + amount)
            await ctx.send(f"🎉 Qazandın! **+{amount}** qəpik.")
        else:
            self.set_coins(ctx.author.id, current - amount)
            await ctx.send(f"😅 Uduzdun! **-{amount}** qəpik.")

    # Sayı saymaca
    @commands.command(name="sayikanal")
    @commands.guild_only()
    @commands.has_guild_permissions(manage_channels=True)
    async def set_count_channel(self, ctx, channel: discord.TextChannel):
        self.conf(ctx.guild.id)["count_channel"] = channel.id
        self.conf(ctx.guild.id)["count"] = 0
        save_data(self.data)
        await ctx.send(f"🔢 Sayı saymaca kanalı: {channel.mention}")

    @commands.Cog.listener()
    async def on_message(self, message):
        if message.author.bot or not message.guild:
            return
        cfg = self.conf(message.guild.id)
        if message.channel.id != cfg.get("count_channel"):
            return
        if not message.content.isdigit():
            return
        expected = int(cfg.get("count", 0)) + 1
        if int(message.content) == expected:
            cfg["count"] = expected
            save_data(self.data)
            await message.add_reaction("✅")
        else:
            cfg["count"] = 0
            save_data(self.data)
            await message.add_reaction("❌")

    # Etiraf
    @commands.command(name="etiraf", aliases=["confess"])
    async def confess(self, ctx, *, text):
        channel_id = self.conf(ctx.guild.id).get("confess_channel") if ctx.guild else None
        channel = self.bot.get_channel(channel_id) if channel_id else None
        if not channel:
            return await ctx.send("Etiraf kanalı qurulmayıb. Admin: !etirafkanal #kanal")
        await channel.send(embed=discord.Embed(title="💌 Anonim etiraf", description=text[:1800], color=discord.Color.purple()))
        await ctx.send("Etirafın anonim göndərildi ✅", delete_after=5)

    @commands.command(name="etirafkanal")
    @commands.guild_only()
    @commands.has_guild_permissions(manage_channels=True)
    async def set_confess_channel(self, ctx, channel: discord.TextChannel):
        self.conf(ctx.guild.id)["confess_channel"] = channel.id
        save_data(self.data)
        await ctx.send(f"Etiraf kanalı: {channel.mention}")

    # Şikayət və üzv giriş/çıxış logu
    @commands.command(name="şikayətkanal", aliases=["sikayetkanal"])
    @commands.guild_only()
    @commands.has_guild_permissions(manage_guild=True)
    async def set_report_channel(self, ctx, channel: discord.TextChannel):
        self.conf(ctx.guild.id)["report_channel"] = channel.id
        save_data(self.data)
        await ctx.send(f"Şikayət və üzv log kanalı: {channel.mention}")

    @commands.command(name="şikayət", aliases=["sikayet", "report"])
    @commands.guild_only()
    async def report(self, ctx, member: discord.Member, *, reason):
        channel = self.bot.get_channel(self.conf(ctx.guild.id).get("report_channel", 0))
        if not channel:
            return await ctx.send("Şikayət kanalı qurulmayıb.")
        await channel.send(f"🚨 **Şikayət**\nŞikayət edən: {ctx.author.mention}\nHədəf: {member.mention}\nSəbəb: {reason[:1000]}")
        await ctx.send("Şikayət moderatorlara göndərildi ✅", delete_after=5)

    @commands.Cog.listener()
    async def on_member_join(self, member):
        channel = self.bot.get_channel(self.conf(member.guild.id).get("report_channel", 0))
        if channel:
            await channel.send(f"📥 **Gələn:** {member.mention} (`{member.id}`)")

    @commands.Cog.listener()
    async def on_member_remove(self, member):
        channel = self.bot.get_channel(self.conf(member.guild.id).get("report_channel", 0))
        if channel:
            await channel.send(f"📤 **Gedən:** {member} (`{member.id}`)")

    # Duel
    @commands.command(name="duel")
    @commands.guild_only()
    async def duel(self, ctx, member: discord.Member, amount: int):
        if member.bot or member == ctx.author or amount < 1:
            return await ctx.send("Düzgün rəqib və məbləğ seç.")
        if self.coins(ctx.author.id) < amount:
            return await ctx.send("Bu qədər qəpiyin yoxdur.")
        key = (ctx.guild.id, member.id)
        if key in self.pending_duels:
            return await ctx.send("Bu istifadəçinin artıq duel dəvəti var.")
        self.pending_duels[key] = (ctx.author.id, amount, time.time())
        await ctx.send(f"⚔️ {member.mention}, {ctx.author.mention} səni **{amount}** qəpiklik dueldə çağırır! `!duelqebul` yaz.")

    @commands.command(name="duelqebul")
    @commands.guild_only()
    async def duel_accept(self, ctx):
        key = (ctx.guild.id, ctx.author.id)
        duel = self.pending_duels.pop(key, None)
        if not duel:
            return await ctx.send("Sənə duel dəvəti yoxdur.")
        challenger, amount, created = duel
        if time.time() - created > 120:
            return await ctx.send("Duel dəvətinin vaxtı bitib.")
        if self.coins(ctx.author.id) < amount or self.coins(challenger) < amount:
            return await ctx.send("Tərəflərdən birində kifayət qədər qəpik yoxdur.")
        winner, loser = (ctx.author.id, challenger) if random.random() < 0.5 else (challenger, ctx.author.id)
        self.set_coins(winner, self.coins(winner) + amount)
        self.set_coins(loser, self.coins(loser) - amount)
        await ctx.send(f"⚔️ Duel bitdi! Qalib: <@{winner}> — **{amount}** qəpik qazandı!")

    # Bayram elanları
    @commands.command(name="bayramkanal")
    @commands.guild_only()
    @commands.has_guild_permissions(manage_guild=True)
    async def set_holiday_channel(self, ctx, channel: discord.TextChannel):
        self.conf(ctx.guild.id)["holiday_channel"] = channel.id
        save_data(self.data)
        await ctx.send(f"Bayram elanları bu kanala gedəcək: {channel.mention}")

    @commands.command(name="bayramelave")
    @commands.guild_only()
    @commands.has_guild_permissions(manage_guild=True)
    async def add_holiday(self, ctx, date: str, *, title: str):
        try:
            datetime.strptime(date, "%d-%m")
        except ValueError:
            return await ctx.send("Tarix formatı: `GG-AA`, məsələn `10-04`.")
        self.conf(ctx.guild.id).setdefault("holidays", {})[date] = title
        save_data(self.data)
        await ctx.send(f"📅 {date}: **{title}** əlavə edildi.")

    @tasks.loop(minutes=30)
    async def holiday_loop(self):
        now = datetime.now(TZ)
        date_key = now.strftime("%d-%m")
        for guild in self.bot.guilds:
            cfg = self.conf(guild.id)
            holiday = {**DEFAULT_HOLIDAYS, **cfg.get("holidays", {})}.get(date_key)
            if not holiday or self.data.setdefault("last_holiday", {}).get(str(guild.id)) == now.strftime("%Y-%m-%d"):
                continue
            channel = self.bot.get_channel(cfg.get("holiday_channel", 0))
            if channel:
                await channel.send(f"🎉 **{holiday}!** Bütün server üzvlərini təbrik edirik! 🇦🇿")
                self.data["last_holiday"][str(guild.id)] = now.strftime("%Y-%m-%d")
                save_data(self.data)

    @holiday_loop.before_loop
    async def before_holidays(self):
        await self.bot.wait_until_ready()

    @commands.command(name="panel")
    @commands.guild_only()
    @commands.has_guild_permissions(manage_guild=True)
    async def panel(self, ctx):
        url = self.bot.cfg.external_url.rstrip("/") if self.bot.cfg.external_url else f"http://localhost:{self.bot.cfg.port}"
        await ctx.send(f"🛠️ Qurucu paneli: {url}/  | Uptime hər saniyə yenilənir.")


# =====================================================================
# 12. ƏLAVƏ FUNKSİYALAR VƏ QURULUŞ PANELİ
# =====================================================================
# Members Intent: üzv giriş/çıxış qeydləri üçün Developer Portal-da da aktiv edin.
_original_intents_default = discord.Intents.default

def _intents_with_members(*args, **kwargs):
    intents = _original_intents_default(*args, **kwargs)
    intents.members = True
    return intents

discord.Intents.default = _intents_with_members

DASHBOARD_HTML = r"""<!doctype html>
<html lang="az">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#10172a"><title>ProBot — Server Qurucu Paneli</title>
<style>
:root{--bg:#0c1222;--side:#101a30;--card:#16233d;--card2:#1b2b49;--line:#2a3d60;--text:#f1f5ff;--muted:#9aabc9;--blue:#728cff;--cyan:#55d6d0;--green:#35d49a;--red:#ff7085;--yellow:#ffc86b;--radius:17px}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:radial-gradient(ellipse at 80% -10%,#233c70 0,transparent 36%),var(--bg);color:var(--text);font:15px Inter,system-ui,Segoe UI,Arial,sans-serif}button,input,select,textarea{font:inherit}button{cursor:pointer}.hidden{display:none!important}
.shell{min-height:100vh;display:grid;grid-template-columns:258px minmax(0,1fr)}.sidebar{position:sticky;top:0;height:100vh;padding:24px 17px;background:rgba(13,22,41,.96);border-right:1px solid var(--line);overflow:auto}.brand{display:flex;align-items:center;gap:12px;font-size:20px;font-weight:850;margin:2px 8px 30px}.brand-mark{width:40px;height:40px;border-radius:13px;display:grid;place-items:center;background:linear-gradient(135deg,#6d8cff,#a16be8);box-shadow:0 8px 24px #6d8cff44}.nav-label{font-size:10px;text-transform:uppercase;letter-spacing:1.7px;color:#7285aa;margin:22px 10px 9px}.nav{display:grid;gap:5px}.nav button{border:0;text-align:left;color:var(--muted);background:transparent;padding:12px 13px;border-radius:11px;display:flex;align-items:center;gap:12px;transition:.18s}.nav button:hover,.nav button.active{background:#203253;color:#fff}.nav .ico{width:20px;text-align:center;font-size:16px}.side-foot{margin:30px 7px 0;padding:14px;border:1px solid var(--line);border-radius:13px;color:var(--muted);font-size:12px;line-height:1.6}
main{min-width:0;padding:30px clamp(16px,3vw,42px);max-width:1600px;width:100%;margin:0 auto}.topbar{display:flex;align-items:center;justify-content:space-between;gap:18px;margin-bottom:28px}.crumb{color:var(--cyan);font-size:11px;letter-spacing:1.8px;text-transform:uppercase;font-weight:800}.topbar h1{font-size:clamp(25px,3vw,34px);margin:7px 0}.muted{color:var(--muted)}.top-actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.live-pill,.user-pill{border:1px solid var(--line);background:#15233b;padding:9px 13px;border-radius:99px;font-size:12px;color:var(--muted)}.live-dot{display:inline-block;width:8px;height:8px;background:var(--green);border-radius:50%;margin-right:7px;box-shadow:0 0 12px #35d49a99}
.page{display:none;animation:fade .2s ease}.page.active{display:block}@keyframes fade{from{opacity:.55;transform:translateY(4px)}to{opacity:1;transform:none}}.page-head{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;margin:8px 0 20px}.page-head h2{margin:0 0 6px;font-size:21px}.page-head p{margin:0;color:var(--muted);font-size:13px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px}.card{min-width:0;background:linear-gradient(145deg,var(--card),#121d32);border:1px solid var(--line);border-radius:var(--radius);padding:19px;box-shadow:0 12px 30px #00000012}.metric-top{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:12px}.metric-icon{font-size:19px}.metric{font-size:29px;letter-spacing:-1px;font-weight:850;margin:15px 0 5px}.hint{font-size:11px;color:var(--muted)}.good{color:var(--green)}.bad{color:var(--red)}.blue{color:#9eb0ff}.two-col{display:grid;grid-template-columns:1.2fr .8fr;gap:15px;margin-top:15px}.card h3{font-size:15px;margin:0 0 15px}.status-row{display:flex;align-items:center;gap:12px;padding:13px;background:var(--card2);border:1px solid #2a3d60;border-radius:12px;margin:9px 0}.status-dot{width:9px;height:9px;border-radius:50%;background:var(--green);box-shadow:0 0 12px #35d49a88}.status-dot.off{background:var(--red);box-shadow:0 0 12px #ff708588}.status-row b{font-size:13px}.status-row small{display:block;color:var(--muted);margin-top:3px;font-size:11px}.feature-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.feature{padding:12px;border:1px solid var(--line);background:var(--card2);border-radius:11px}.feature b{display:block;font-size:12px;margin-bottom:5px}.feature span{font-size:11px;color:var(--muted)}
.btn{border:0;border-radius:10px;padding:11px 15px;background:var(--blue);color:white;font-weight:750;font-size:12px;box-shadow:0 7px 18px #728cff2b}.btn:hover{filter:brightness(1.1)}.btn.secondary{background:#263a5e;box-shadow:none}.btn.danger{background:#8d344b;box-shadow:none}.btn:disabled{opacity:.5;cursor:not-allowed}.form-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.field{display:grid;gap:7px}.field label{font-size:12px;font-weight:700;color:#dce5fa}.field input,.field select,.field textarea{width:100%;min-width:0;background:#0e192d;border:1px solid #304568;border-radius:10px;padding:11px 12px;color:var(--text);outline:none}.field input:focus,.field select:focus,.field textarea:focus{border-color:var(--blue);box-shadow:0 0 0 3px #728cff22}.field textarea{min-height:130px;resize:vertical}.field small{font-size:10px;color:var(--muted);line-height:1.5}.form-actions{display:flex;align-items:center;gap:10px;margin-top:17px;flex-wrap:wrap}.notice{padding:12px 14px;border-radius:10px;background:#1a3150;border:1px solid #31527d;color:#c7d8f8;font-size:12px;line-height:1.55;margin:0 0 15px}.notice.warn{background:#3a2c19;border-color:#71542b;color:#ffe0a2}.command-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}.command{background:#0f1a2e;border:1px solid var(--line);border-radius:10px;padding:11px;font:12px ui-monospace,monospace;color:#b9c8ff}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:12px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:700}.tag{display:inline-block;padding:4px 8px;border-radius:30px;background:#1e3b37;color:#8ce8c3;font-size:10px}.empty{padding:25px;text-align:center;color:var(--muted);font-size:12px}.login-wrap{min-height:100vh;display:grid;place-items:center;padding:20px;background:radial-gradient(circle at 50% 0,#233d70,transparent 45%),var(--bg)}.login-card{width:min(420px,100%);padding:30px;background:var(--card);border:1px solid var(--line);border-radius:20px;box-shadow:0 30px 90px #0006}.login-card .brand{margin:0 0 22px}.login-card h1{font-size:23px;margin:0 0 8px}.login-card p{font-size:12px;color:var(--muted);line-height:1.6}.login-card .field{margin:18px 0}.toast{position:fixed;right:22px;bottom:22px;z-index:10;padding:13px 17px;border-radius:12px;background:#203a5a;border:1px solid #3d5f88;color:white;box-shadow:0 15px 35px #0005;font-size:12px;max-width:min(380px,90vw)}.mobile-menu{display:none}.footer{text-align:center;color:#7183a5;font-size:10px;padding:25px 0 10px}
@media(max-width:1050px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.two-col{grid-template-columns:1fr}.shell{grid-template-columns:220px minmax(0,1fr)}.command-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:720px){.shell{display:block}.sidebar{position:relative;height:auto;padding:14px;border-right:0;border-bottom:1px solid var(--line)}.brand{margin:0 5px 12px}.nav-label,.side-foot{display:none}.nav{display:flex;overflow:auto}.nav button{white-space:nowrap;padding:9px 11px}.nav .ico{display:none}main{padding:20px 14px}.topbar{align-items:flex-start;flex-direction:column}.form-grid{grid-template-columns:1fr}.page-head{align-items:flex-start;flex-direction:column}}
@media(max-width:430px){.grid{gap:8px}.card{padding:14px}.metric{font-size:23px}.feature-grid{grid-template-columns:1fr}.command-grid{grid-template-columns:1fr}.live-pill{display:none}}
</style>
</head>
<body>
<div id="login" class="login-wrap">
  <section class="login-card">
    <div class="brand"><div class="brand-mark">✦</div> ProBot Qurucu</div>
    <h1>İdarəetmə panelinə giriş</h1>
    <p>Panelə daxil olmaq üçün Render mühit dəyişənlərində təyin etdiyin DASHBOARD_PASSWORD şifrəsini yaz.</p>
    <form id="loginForm"><div class="field"><label for="password">Panel şifrəsi</label><input id="password" type="password" autocomplete="current-password" required minlength="8" placeholder="Şifrənizi daxil edin"></div><button class="btn" style="width:100%" type="submit">Daxil ol</button></form>
    <p id="loginError" class="bad" aria-live="polite"></p>
  </section>
</div>
<div id="app" class="shell hidden">
  <aside class="sidebar">
    <div class="brand"><div class="brand-mark">✦</div> ProBot Qurucu</div>
    <div class="nav-label">Əsas</div>
    <nav class="nav">
      <button class="active" data-page="overview"><span class="ico">◈</span>Ümumi baxış</button>
      <button data-page="settings"><span class="ico">⚙</span>Server qurulması</button>
      <button data-page="moderation"><span class="ico">🛡</span>Moderasiya</button>
      <button data-page="economy"><span class="ico">🪙</span>İqtisadiyyat</button>
      <button data-page="community"><span class="ico">💬</span>İcma alətləri</button>
      <button data-page="holidays"><span class="ico">🎉</span>Bayramlar</button>
      <button data-page="commands"><span class="ico">⌘</span>Əmrlər</button>
    </nav>
    <div class="nav-label">Hesab</div>
    <nav class="nav"><button id="logout"><span class="ico">⇥</span>Çıxış</button></nav>
    <div class="side-foot">🔒 Qorunan idarəetmə paneli<br>Parametrlər seçilən Discord serverinə yazılır.</div>
  </aside>
  <main>
    <header class="topbar"><div><div class="crumb">Discord bot idarəetməsi</div><h1 id="pageTitle">Ümumi baxış</h1><div class="muted" style="font-size:12px">Botun vəziyyətini izlə və server parametrlərini qur.</div></div><div class="top-actions"><span class="live-pill"><i class="live-dot"></i><span id="updated">Canlı</span></span><span class="user-pill" id="serverBadge">Server seçilməyib</span></div></header>
    <section class="page active" id="page-overview">
      <div class="page-head"><div><h2>Bot statistikası</h2><p>Göstəricilər avtomatik yenilənir.</p></div><button class="btn secondary" id="refresh">↻ Yenilə</button></div>
      <div class="grid">
        <article class="card"><div class="metric-top">Bot statusu <span class="metric-icon">◉</span></div><div class="metric good" id="botStatus">Yoxlanır</div><div class="hint">Discord bağlantısı</div></article>
        <article class="card"><div class="metric-top">Uptime <span class="metric-icon">◷</span></div><div class="metric" id="uptime">—</div><div class="hint">Fasiləsiz işləmə müddəti</div></article>
        <article class="card"><div class="metric-top">Server sayı <span class="metric-icon">▣</span></div><div class="metric" id="guildCount">—</div><div class="hint">Qoşulduğu Discord serverləri</div></article>
        <article class="card"><div class="metric-top">Üzv sayı <span class="metric-icon">♙</span></div><div class="metric" id="memberCount">—</div><div class="hint">Bütün serverlər üzrə təxmini</div></article>
      </div>
      <div class="two-col">
        <article class="card"><h3>⚡ Sistem vəziyyəti</h3><div class="status-row"><i class="status-dot" id="statusDot"></i><div><b id="connectionText">Yoxlanılır</b><small>Discord gateway bağlantısı</small></div></div><div class="status-row"><span>🤖</span><div><b>AI modeli</b><small id="modelName">—</small></div></div><div class="status-row"><span>🔄</span><div><b>Canlı yenilənmə</b><small>Statistika hər saniyə yenilənir</small></div></div></article>
        <article class="card"><h3>🧩 Bot funksiyaları</h3><div class="feature-grid"><div class="feature"><b>🛡️ Moderasiya</b><span>Ban, kick, mute</span></div><div class="feature"><b>🪙 Owo</b><span>Balans, daily, gamble</span></div><div class="feature"><b>🔢 Sayma</b><span>Sayma oyunu</span></div><div class="feature"><b>💌 Etiraf</b><span>Anonim mesaj</span></div><div class="feature"><b>⚔️ Duel</b><span>Virtual duel</span></div><div class="feature"><b>🎉 Bayram</b><span>Avtomatik elanlar</span></div></div></article>
      </div>
    </section>
    <section class="page" id="page-settings">
      <div class="page-head"><div><h2>Server qurulması</h2><p>Kanalları seç və parametrləri yadda saxla.</p></div></div>
      <div class="notice">Bu bölmə hazır bot kodunda mövcud olan sayma, etiraf, şikayət/log və bayram kanallarını idarə edir. Seçimlər Discord serverinə uyğun yoxlanılır.</div>
      <article class="card"><div class="field" style="max-width:520px"><label for="guildSelect">Discord serveri</label><select id="guildSelect"><option value="">Serverlər yüklənir...</option></select><small>Parametrləri dəyişmək istədiyin serveri seç.</small></div>
        <div class="form-grid" style="margin-top:18px">
          <div class="field"><label for="countChannel">Sayma kanalı</label><select id="countChannel"><option value="">Söndürülüb</option></select></div>
          <div class="field"><label for="confessChannel">Anonim etiraf kanalı</label><select id="confessChannel"><option value="">Söndürülüb</option></select></div>
          <div class="field"><label for="reportChannel">Şikayət və üzv log kanalı</label><select id="reportChannel"><option value="">Söndürülüb</option></select></div>
          <div class="field"><label for="holidayChannel">Bayram elan kanalı</label><select id="holidayChannel"><option value="">Söndürülüb</option></select></div>
        </div>
        <div class="form-actions"><button class="btn" id="saveSettings">Parametrləri yadda saxla</button><span class="hint" id="saveState" aria-live="polite"></span></div>
      </article>
    </section>
    <section class="page" id="page-moderation">
      <div class="page-head"><div><h2>Moderasiya</h2><p>Moderasiya əmrlərinin xülasəsi.</p></div></div>
      <div class="grid"><article class="card"><div class="metric">🔨 Ban</div><div class="hint">!ban @üzv səbəb</div></article><article class="card"><div class="metric">👢 Kick</div><div class="hint">!kick @üzv səbəb</div></article><article class="card"><div class="metric">🔇 Mute</div><div class="hint">!mute @üzv dəqiqə</div></article><article class="card"><div class="metric">🔊 Unmute</div><div class="hint">!unmute @üzv</div></article></div>
      <div class="notice warn" style="margin-top:15px">Təhlükəsizlik: bu panel moderasiya icazələrini Discord rol sistemindən götürür. Burada icazəsiz istifadəçiyə ban/kick düyməsi verilmir.</div>
    </section>
    <section class="page" id="page-economy">
      <div class="page-head"><div><h2>İqtisadiyyat</h2><p>Virtual qəpik sistemi və oyun əmrləri.</p></div></div>
      <div class="grid"><article class="card"><div class="metric">💰 Balans</div><div class="hint">!bal və ya !pul</div></article><article class="card"><div class="metric">🎁 Daily</div><div class="hint">!daily — gündəlik bonus</div></article><article class="card"><div class="metric">🧰 Work</div><div class="hint">!work — işlə və qazan</div></article><article class="card"><div class="metric">🎲 Gamble</div><div class="hint">!gamble məbləğ</div></article></div>
      <div class="notice" style="margin-top:15px">Bu qəpiklər yalnız Discord botunun daxili oyun balansıdır; real pul və ya real qumar xidməti deyil.</div>
    </section>
    <section class="page" id="page-community">
      <div class="page-head"><div><h2>İcma alətləri</h2><p>Etiraf, şikayət, sayma və duel.</p></div></div>
      <div class="feature-grid"><div class="card"><h3>💌 Anonim etiraf</h3><p class="hint">!etiraf mətn</p></div><div class="card"><h3>📨 Şikayət</h3><p class="hint">!şikayət @üzv səbəb</p></div><div class="card"><h3>🔢 Sayma oyunu</h3><p class="hint">!sayikanal #kanal</p></div><div class="card"><h3>⚔️ Duel</h3><p class="hint">!duel @üzv məbləğ / !duelqebul</p></div></div>
    </section>
    <section class="page" id="page-holidays">
      <div class="page-head"><div><h2>Bayramlar</h2><p>Avtomatik bayram elanları.</p></div></div>
      <article class="card"><h3>Əlavə bayram</h3><div class="form-grid"><div class="field"><label for="holidayDate">Tarix (GG-AA)</label><input id="holidayDate" placeholder="10-04" maxlength="5"></div><div class="field"><label for="holidayTitle">Bayram adı</label><input id="holidayTitle" placeholder="Ramazan bayramı"></div></div><div class="form-actions"><button class="btn" id="addHoliday">Bayramı əlavə et</button><span class="hint">Əmr: !bayramelave GG-AA ad</span></div><div class="notice" style="margin-top:15px">Novruz, 28 May, 15 İyun, 26 İyun, 8 Noyabr, 9 Noyabr, 31 Dekabr və 20 Yanvar tarixləri standart siyahıdadır. Ramazan və Qurban bayramlarının tarixi hər il dəyişdiyi üçün əl ilə əlavə edilməlidir.</div></article>
    </section>
    <section class="page" id="page-commands">
      <div class="page-head"><div><h2>Əmr siyahısı</h2><p>Botun əsas prefix əmrləri.</p></div></div>
      <article class="card"><div class="command-grid"><div class="command">!help</div><div class="command">!ban @üzv</div><div class="command">!kick @üzv</div><div class="command">!mute @üzv</div><div class="command">!unmute @üzv</div><div class="command">!bal</div><div class="command">!daily</div><div class="command">!work</div><div class="command">!gamble məbləğ</div><div class="command">!duel @üzv məbləğ</div><div class="command">!duelqebul</div><div class="command">!etiraf mətn</div><div class="command">!şikayət @üzv səbəb</div><div class="command">!sayikanal #kanal</div><div class="command">!etirafkanal #kanal</div><div class="command">!şikayətkanal #kanal</div><div class="command">!bayramkanal #kanal</div><div class="command">!bayramelave GG-AA ad</div><div class="command">!panel</div></div></article>
    </section>
    <div class="footer">ProBot Qurucu Panel · HTML / CSS / JavaScript · Discord bot API</div>
  </main>
</div>
<div id="toast" class="toast hidden" role="status"></div>
<script>
'use strict';
const $=id=>document.getElementById(id);
let token=sessionStorage.getItem('panel_token')||'';
let guilds=[];
const pageNames={overview:'Ümumi baxış',settings:'Server qurulması',moderation:'Moderasiya',economy:'İqtisadiyyat',community:'İcma alətləri',holidays:'Bayramlar',commands:'Əmr siyahısı'};
function toast(message){const t=$('toast');t.textContent=message;t.classList.remove('hidden');clearTimeout(toast.timer);toast.timer=setTimeout(()=>t.classList.add('hidden'),3200)}
function showApp(){ $('login').classList.add('hidden');$('app').classList.remove('hidden'); }
function showLogin(){ $('app').classList.add('hidden');$('login').classList.remove('hidden'); }
function duration(value){let n=Math.max(0,Number(value)||0);const d=Math.floor(n/86400);n%=86400;const h=Math.floor(n/3600);n%=3600;const m=Math.floor(n/60);const s=Math.floor(n%60);return `${d}g ${h}s ${m}d ${s}san`;}
async function api(url,options={}){const headers={...(options.headers||{}),'Content-Type':'application/json'};if(token)headers.Authorization='Bearer '+token;const response=await fetch(url,{...options,headers,cache:'no-store'});let data={};try{data=await response.json()}catch{}if(response.status===401){logout();throw new Error(data.error||'Sessiya bitib. Yenidən daxil ol.')}if(!response.ok)throw new Error(data.error||`Xəta: ${response.status}`);return data;}
async function logout(){try{if(token)await fetch('/api/logout',{method:'POST',headers:{Authorization:'Bearer '+token}});}catch{}token='';sessionStorage.removeItem('panel_token');showLogin();}
$('loginForm').addEventListener('submit',async e=>{e.preventDefault();$('loginError').textContent='';try{const result=await api('/api/login',{method:'POST',body:JSON.stringify({password:$('password').value})});token=result.token;sessionStorage.setItem('panel_token',token);$('password').value='';showApp();await loadGuilds();await refreshHealth();}catch(err){$('loginError').textContent=err.message;}});
$('logout').addEventListener('click',logout);
document.querySelectorAll('[data-page]').forEach(button=>button.addEventListener('click',()=>{document.querySelectorAll('[data-page]').forEach(x=>x.classList.toggle('active',x===button));document.querySelectorAll('.page').forEach(x=>x.classList.toggle('active',x.id==='page-'+button.dataset.page));$('pageTitle').textContent=pageNames[button.dataset.page]||'Panel';}));
async function refreshHealth(){try{const d=await api('/api/health');$('botStatus').textContent=d.status==='ok'?'Online':'Başlayır';$('botStatus').className='metric '+(d.status==='ok'?'good':'bad');$('statusDot').classList.toggle('off',d.status!=='ok');$('connectionText').textContent=d.status==='ok'?'Bot Discord-a qoşulub':'Bot başladılır';$('uptime').textContent=duration(d.uptime_seconds);$('guildCount').textContent=Number(d.guilds||0).toLocaleString('az-AZ');$('memberCount').textContent=Number(d.members||0).toLocaleString('az-AZ');$('modelName').textContent=d.model||'—';$('updated').textContent='Yeniləndi: '+new Date().toLocaleTimeString('az-AZ');}catch(err){$('botStatus').textContent='Offline';$('botStatus').className='metric bad';$('statusDot').classList.add('off');$('connectionText').textContent=err.message;}}
async function loadGuilds(){const d=await api('/api/guilds');guilds=d.guilds||[];const select=$('guildSelect');select.innerHTML='';if(!guilds.length){select.add(new Option('Botun serveri yoxdur',''));return;}guilds.forEach(g=>select.add(new Option(g.name,g.id)));$('serverBadge').textContent=guilds.length+' server';await loadConfig();}
function fillChannels(id,channels,selected){const select=$(id);select.innerHTML='';select.add(new Option('Söndürülüb',''));channels.forEach(c=>select.add(new Option('#'+c.name,c.id)));select.value=selected?String(selected):'';}
async function loadConfig(){const id=$('guildSelect').value;if(!id)return;const guild=guilds.find(g=>g.id===id);if(!guild)return;const c=await api('/api/config?guild_id='+encodeURIComponent(id));fillChannels('countChannel',guild.channels,c.count_channel);fillChannels('confessChannel',guild.channels,c.confess_channel);fillChannels('reportChannel',guild.channels,c.report_channel);fillChannels('holidayChannel',guild.channels,c.holiday_channel);}
$('guildSelect').addEventListener('change',()=>loadConfig().catch(e=>toast(e.message)));
$('saveSettings').addEventListener('click',async()=>{const id=$('guildSelect').value;if(!id)return toast('Əvvəl server seç.');$('saveState').textContent='Yadda saxlanılır...';try{await api('/api/config',{method:'POST',body:JSON.stringify({guild_id:id,count_channel:$('countChannel').value,confess_channel:$('confessChannel').value,report_channel:$('reportChannel').value,holiday_channel:$('holidayChannel').value})});$('saveState').textContent='Yadda saxlandı ✓';toast('Server parametrləri saxlandı.');}catch(e){$('saveState').textContent='';toast(e.message);}});
$('addHoliday').addEventListener('click',async()=>{const id=$('guildSelect').value;if(!id)return toast('Əvvəl server seç.');const date=$('holidayDate').value.trim();const title=$('holidayTitle').value.trim();if(!/^\d{2}-\d{2}$/.test(date)||!title)return toast('Tarixi GG-AA yaz və bayram adını daxil et.');try{await api('/api/holiday',{method:'POST',body:JSON.stringify({guild_id:id,date,title})});$('holidayDate').value='';$('holidayTitle').value='';toast('Bayram əlavə edildi.');}catch(e){toast(e.message);}});
$('refresh').addEventListener('click',refreshHealth);
if(token){showApp();loadGuilds().then(refreshHealth).catch(()=>logout());}else showLogin();
setInterval(()=>{if(token)refreshHealth();},1000);
</script>
</body></html>"""


def _dashboard_token_ok(self, request):
    token = request.headers.get("Authorization", "")
    if not token.startswith("Bearer "):
        return False
    token = token[7:].strip()
    sessions = getattr(self, "_dashboard_sessions", {})
    expiry = sessions.get(token, 0)
    if expiry < time.time():
        sessions.pop(token, None)
        return False
    return True


async def _api_login(self, request):
    password = env_str("DASHBOARD_PASSWORD")
    if len(password) < 8:
        return web.json_response({"error": "Panel şifrəsi qurulmayıb. Render-də DASHBOARD_PASSWORD (ən azı 8 simvol) əlavə et."}, status=503)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Yanlış JSON sorğusu."}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"error": "Yanlış sorğu formatı."}, status=400)
    supplied = str(body.get("password", ""))
    if not secrets.compare_digest(supplied, password):
        return web.json_response({"error": "Şifrə yanlışdır."}, status=401)
    sessions = getattr(self, "_dashboard_sessions", {})
    now = time.time()
    self._dashboard_sessions = {k: v for k, v in sessions.items() if v > now}
    token = secrets.token_urlsafe(32)
    self._dashboard_sessions[token] = now + 12 * 60 * 60
    return web.json_response({"token": token, "expires_in": 43200})


async def _api_logout(self, request):
    token = request.headers.get("Authorization", "")
    if token.startswith("Bearer "):
        getattr(self, "_dashboard_sessions", {}).pop(token[7:].strip(), None)
    return web.json_response({"ok": True})


async def _api_health(self, request):
    if not _dashboard_token_ok(self, request):
        return web.json_response({"error": "Giriş tələb olunur."}, status=401)
    return web.json_response({
        "status": "ok" if self.is_ready() else "starting",
        "uptime_seconds": int(time.time() - self.started_at),
        "guilds": len(self.guilds),
        "members": sum(g.member_count or len(g.members) for g in self.guilds),
        "model": self.ai.primary,
    })


async def _api_guilds(self, request):
    if not _dashboard_token_ok(self, request):
        return web.json_response({"error": "Giriş tələb olunur."}, status=401)
    result = []
    for guild in self.guilds:
        channels = [{"id": str(c.id), "name": c.name} for c in guild.text_channels]
        result.append({"id": str(guild.id), "name": guild.name, "channels": channels})
    return web.json_response({"guilds": result})


async def _api_config(self, request):
    if not _dashboard_token_ok(self, request):
        return web.json_response({"error": "Giriş tələb olunur."}, status=401)
    extras = getattr(self, "extras", None)
    if extras is None:
        return web.json_response({"error": "Bot modulları hələ yüklənməyib."}, status=503)
    if request.method == "GET":
        guild_id = request.query.get("guild_id", "")
    else:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "Yanlış JSON sorğusu."}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "Yanlış sorğu formatı."}, status=400)
        guild_id = str(body.get("guild_id", ""))
    guild = self.get_guild(int(guild_id)) if guild_id.isdigit() else None
    if guild is None:
        return web.json_response({"error": "Server tapılmadı."}, status=404)
    cfg = extras.conf(guild.id)
    if request.method == "GET":
        return web.json_response({k: cfg.get(k) for k in ("count_channel", "confess_channel", "report_channel", "holiday_channel")})
    allowed = ("count_channel", "confess_channel", "report_channel", "holiday_channel")
    for key in allowed:
        raw = body.get(key, "")
        if raw in (None, ""):
            cfg.pop(key, None)
            continue
        try:
            channel_id = int(raw)
        except (TypeError, ValueError):
            return web.json_response({"error": f"{key} kanal ID-si düzgün deyil."}, status=400)
        channel = guild.get_channel(channel_id)
        if not isinstance(channel, discord.TextChannel):
            return web.json_response({"error": f"{key} yalnız bu serverdəki mətn kanalı ola bilər."}, status=400)
        cfg[key] = channel_id
    save_data(extras.data)
    return web.json_response({"ok": True})


async def _api_holiday(self, request):
    if not _dashboard_token_ok(self, request):
        return web.json_response({"error": "Giriş tələb olunur."}, status=401)
    extras = getattr(self, "extras", None)
    if extras is None:
        return web.json_response({"error": "Bot modulları hələ yüklənməyib."}, status=503)
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return web.json_response({"error": "Yanlış sorğu formatı."}, status=400)
        guild_id = int(body.get("guild_id", 0))
        date = str(body.get("date", ""))
        title = str(body.get("title", "")).strip()
        datetime.strptime(date, "%d-%m")
    except (ValueError, TypeError):
        return web.json_response({"error": "Tarix GG-AA formatında olmalıdır."}, status=400)
    if not title or len(title) > 100:
        return web.json_response({"error": "Bayram adı 1-100 simvol olmalıdır."}, status=400)
    guild = self.get_guild(guild_id)
    if guild is None:
        return web.json_response({"error": "Server tapılmadı."}, status=404)
    extras.conf(guild_id).setdefault("holidays", {})[date] = title
    save_data(extras.data)
    return web.json_response({"ok": True})


async def _dashboard_root(self, request):
    return web.Response(text=DASHBOARD_HTML, content_type="text/html")


async def _start_web_with_dashboard(self):
    app = web.Application(client_max_size=64 * 1024)
    app.router.add_get("/", self._web_root)
    app.router.add_get("/health", self._web_health)
    app.router.add_post("/api/login", lambda req: _api_login(self, req))
    app.router.add_post("/api/logout", lambda req: _api_logout(self, req))
    app.router.add_get("/api/health", lambda req: _api_health(self, req))
    app.router.add_get("/api/guilds", lambda req: _api_guilds(self, req))
    app.router.add_get("/api/config", lambda req: _api_config(self, req))
    app.router.add_post("/api/config", lambda req: _api_config(self, req))
    app.router.add_post("/api/holiday", lambda req: _api_holiday(self, req))
    self._runner = web.AppRunner(app, access_log=None)
    await self._runner.setup()
    await web.TCPSite(self._runner, "0.0.0.0", self.cfg.port).start()
    log.info("Dashboard və health server %s portunda başladı", self.cfg.port)


# The dashboard uses the same aiohttp server and existing bot instance.
AIBot._web_root = _dashboard_root
AIBot._start_web = _start_web_with_dashboard

_original_setup_hook = AIBot.setup_hook
async def _setup_hook_with_extras(self):
    await _original_setup_hook(self)
    self.extras = ExtraFeatures(self)
    await self.add_cog(self.extras)
AIBot.setup_hook = _setup_hook_with_extras


if __name__ == "__main__":
    main()
