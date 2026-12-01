# Kino Kanal Avtomatlashtirish Tizimi

Muhokama guruhiga tashlangan qisqa kino lavhalarini **Gemini AI** yordamida aniqlab, **Asilmedia** sayti va Telegram botidan to'liq kinoni topib, o'zimizning maxfiy baza-kanal/botga saqlaydigan hamda asosiy kanalga post joylaydigan avtomatlashtirish tizimi.

## Qanday ishlaydi?

1. **Muhokama guruhi (`DISCUSSION_GROUP_ID`)**: Kimdir qisqa video lavha tashlaydi.
2. **Gemini API**: Video lavhani tahlil qilib, kino nomi (o'zbekcha/inglizcha/ruscha), yili, qisqa tavsif va ishonchlilik darajasini aniqlaydi.
3. **Asilmedia qidiruvi**: `asilmedia.org` saytidan kinoni qidiradi va `yuklash.php` orqali Asilmedia Telegram boti (`@asilmediabot`) havolasini oladi.
4. **Ish rejimi (`WORK_MODE`)**:
   - `hybrid` *(tavsiya etiladi)*: Adminlarga video + topilgan kino nomi + Asilmedia natijalari tugmalar bilan yuboriladi. Admin tasdiqlasa yoki boshqa nom kiritsa, davom etadi.
   - `auto`: Admin tasdig'isiz darhol yuklab kanalga joylaydi.
5. **Userbot (`Telethon`)**: Asilmedia botiga `/start <payload>` yuboradi, mos sifatni (`720p` va h.k.) tanlaydi va kelgan to'liq kinoni to'g'ridan-to'g'ri maxfiy baza kanalga (`STORAGE_CHANNEL_ID`) saqlaydi.
6. **Kanal va Bot**: Baza koddagi kinoni SQLite'ga yozadi va asosiy kanalga (`TARGET_CHANNEL_ID`) o'sha qisqa lavhani + **"🎬 To'liq kinoni yuklab olish"** tugmasini (`t.me/sizning_bot?start=KOD`) joylaydi.

## O'rnatish

1. Kutubxonalarni o'rnating:
   ```bash
   pip install -r requirements.txt
   ```

2. `.env.example` faylidan nusxa olib `.env` yarating va barcha qiymatlarni to'ldiring:
   ```bash
   copy .env.example .env
   ```

3. Telegram sozlamalari:
   - **Bot (`@BotFather`)**: `BOT_TOKEN` va `BOT_USERNAME` ni oling. Botni **muhokama guruhi**, **asosiy kanal** va **maxfiy baza kanal**ga **Admin** qilib qo'shing (xabar o'qish va post joylash huquqi bilan).
   - **Userbot (`my.telegram.org`)**: `API_ID` va `API_HASH` ni oling. Userbot akkauntini **muhokama guruhi**ga a'zo qiling va **maxfiy baza kanal** (`STORAGE_CHANNEL_ID`)ga **Admin** qiling (video yuborish huquqi bilan).
   - **Gemini API (`aistudio.google.com`)**: `GEMINI_API_KEY` ni oling.

4. Ishga tushirish (birinchi marta Telethon telefon raqami va SMS kodni so'raydi):
   ```bash
   python -m src.main
   ```

## Admin buyruqlari (bot bilan shaxsiy chatda)

- `/mode` — `hybrid` (admin tasdiqlashi) va `auto` (to'liq avtomatik) rejimlari orasida almashtirish.
- `/quality <720p|1080p|480p>` — standart sifatni o'zgartirish.
- `/setcode <raqam>` — `@UzKinoMov1eBot` uchun navbatdagi kodni o'rnatish.
- `/addadmin <id>` | `/deladmin <id>` | `/admins` — qo'shimcha adminlarni boshqarish.
- `/stats` — bazadagi kinolar va kunlik Asilmedia limiti (`X/30`) statistikasi.
- `/search <nom>` — Asilmedia saytidan tezkor qidirish va yuklash.

## Bulutli serverga (Koyeb / Railway / Render) joylash

1. Lokal botni to'xtatib, Telethon sessiyasini satr ko'rinishida oling (serverda SMS kod so'ramasligi uchun):
   ```powershell
   .\.venv\Scripts\python.exe scripts/export_session.py
   ```
2. Loyihani GitHub'ga yuklang (`Dockerfile`, `Procfile` va `PORT` health-check tayyor).
3. Koyeb (bepul reja), Railway yoki Render'da yangi xizmat ochib, `.env` dagi barcha qiymatlarni + `TELETHON_STRING_SESSION` ni Environment Variables ga kiriting.
