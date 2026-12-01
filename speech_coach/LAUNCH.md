# Launching Better Yapper

The code for a paid public app is done: accounts, free limits, Pro, Paddle checkout and webhook,
pricing/terms/privacy/refund pages. What is left needs **your** accounts and identity, so only you can do it.

Total cost to start: **about $10 a year** (the domain). Everything else is free until you earn.

---

## How it runs (and why)

YouTube blocks downloads from cloud servers, but not from home internet. So the public site runs
**on this laptop**, and a free **Cloudflare Tunnel** connects your domain to it. Pasting YouTube links works
exactly like it does now.

Limits of this setup: the laptop must stay on and online, and it can serve a handful of people at once.
That is fine for the first customers. When money comes in, move to a real server plus a "laptop worker"
for YouTube downloads (ask Claude to build it then).

---

## Step 1: Domain + Cloudflare (about 20 min, about $10/year)

1. Make a free account at cloudflare.com.
2. Buy a domain in Cloudflare (Domain Registration > Register). Example: `betteryapper.com` if free.
3. Install the tunnel tool on this laptop:
   ```bash
   curl -L -o /tmp/cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
   sudo dpkg -i /tmp/cloudflared.deb
   ```
4. Connect it to your domain:
   ```bash
   cloudflared tunnel login                 # opens the browser, pick your domain
   cloudflared tunnel create betteryapper
   cloudflared tunnel route dns betteryapper betteryapper.com
   ```
5. Run it (keep this running, or install it as a service with `sudo cloudflared service install`):
   ```bash
   cloudflared tunnel run --url http://127.0.0.1:8765 betteryapper
   ```

## Step 2: Settings

```bash
cd ~/Desktop/Projects/agents/speech_coach
cp .env.example .env      # then edit .env: BY_PUBLIC=1, your contact email
./run.sh --no-browser
```
Open your domain. Sign up with your own email to check it works.

## Step 3: Paddle (payments, free to join, about 5% + 50c per sale)

1. Sign up at paddle.com. First make a **sandbox** account (sandbox-vendors.paddle.com) to test with fake cards.
2. Catalog > Products > New: "Better Yapper Pro". Add two prices: **$7 / month** and **$49 / year**.
   Copy both price IDs (`pri_...`) into `.env`.
3. Developer tools > Authentication > create a **client-side token**, put it in `PADDLE_CLIENT_TOKEN`.
4. Developer tools > Notifications > New destination:
   - URL: `https://YOUR-DOMAIN/api/paddle/webhook`
   - Events: all `subscription.*` events
   - Copy its **secret key** into `PADDLE_WEBHOOK_SECRET`.
5. Checkout settings > set your **default payment link** to `https://YOUR-DOMAIN/`.
6. Restart `./run.sh`, sign up, click Go Pro, pay with Paddle's test card. Your badge should turn **PRO** within seconds.
7. When it works: apply for the **live** account. Paddle checks your identity and your website
   (it looks for the pricing, terms, privacy and refund pages, which already exist).
   After approval, repeat steps 2 to 5 in the live dashboard, set `PADDLE_ENV=production`, restart.

## Step 4: Keep it running

- Laptop on, lid-close sleep off: Settings > Power > "Automatic suspend: off".
- If you restart the laptop, start `./run.sh --no-browser` and the tunnel again.
- Back up `data/` now and then (it holds accounts and analysed talks). Never share `data/secret.key` or `.env`.

---

## Getting the first paying users (this matters more than more features)

The app makes its own marketing. You already edit short videos:

1. Pick a famous talk (Jobs, Obama, a viral TED talk), load it in Better Yapper.
2. Screen-record the big stress subtitles while the speaker talks (about 20 to 40 seconds).
3. Post as a Reel/Short/TikTok: *"Why Steve Jobs sounds so confident: watch where he pauses"*.
   Put **betteryapper.com** on screen and in the bio.
4. One clip a day for 14 days. Each one is also a free library talk on the site.

First goal: **one stranger pays $7.** Then talk to them, and ask what made them pay.

## Still to verify (not tested yet)

- A real Paddle sandbox checkout end to end (the webhook was tested with signed test events only).
- The site through a Cloudflare Tunnel from another phone or network.
- Two or more people using it at the same time on this laptop.
