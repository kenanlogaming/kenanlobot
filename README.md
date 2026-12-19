# kenanlo - Discord AI Bot (Gemini)
 
Mention, DM, reply və ya AI kanalında yazılan mesajlara Gemini ilə cavab verən rəsmi Discord botu.
 
## Məcburi mühit dəyişənləri (Render -> Environment)
 
- `DISCORD_TOKEN` - Discord bot tokeni
- `GEMINI_API_KEY` - Gemini API açarı
 
## İstəyə bağlı dəyişənlər
 
`GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`, `AI_CHANNEL_ID`, `OWNER_IDS`, `BOT_PREFIX`,
`USER_COOLDOWN_SECONDS`, `USER_PER_MINUTE_LIMIT`, `HISTORY_TTL_SECONDS`, `KEEP_ALIVE`
(nümunə üçün `.env.example` faylına bax).
 
## Render
 
- Növ: Web Service, Language: Python 3
- Build Command: `pip install -r requirements.txt`
- Start Command: `python bot.py`
 
## Əmrlər
 
`!help` yazaraq tam siyahıya baxın.
 
