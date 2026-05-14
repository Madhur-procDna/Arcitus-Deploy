This is a [Next.js](https://nextjs.org) project bootstrapped with [`create-next-app`](https://nextjs.org/docs/app/api-reference/cli/create-next-app).

## Takeda SDA backend

The chat UI calls the Python QA API (`POST /query`):

1. Start the API from **`Backend/src`** (see `Backend/README.md`). **`Backend/run_api.ps1`** uses **`8001`** (see `$API_PORT` in that file). **`SDA_BACKEND_URL`** in **`Frontendd/.env.local`** must point at that origin; when unset it defaults via **`Frontendd/src/config/sdaBackend.ts`** to **`http://127.0.0.1:8001`**.

   Manual run (pick any port; must match **`SDA_BACKEND_URL`**):

   `uvicorn api_server:app --reload --host 127.0.0.1 --port 8001`

2. Copy **`.env.local.example`** → **`.env.local`**. Chat uses **`/api/query`** (Next proxies using **`SDA_BACKEND_URL`**). Optional browser-direct: set **`NEXT_PUBLIC_QUERY_DIRECT_BACKEND=1`** **and** **`NEXT_PUBLIC_SERVER_URL`** (usually the same as **`SDA_BACKEND_URL`**) — requires CORS on the API.

3. Run `npm run dev` and open [http://localhost:3000](http://localhost:3000).

## Getting Started

First, run the development server:

```bash
npm run dev
# or
yarn dev
# or
pnpm dev
# or
bun dev
```

Open [http://localhost:3000](http://localhost:3000) with your browser to see the result.

You can start editing the page by modifying `app/page.tsx`. The page auto-updates as you edit the file.

This project uses [`next/font`](https://nextjs.org/docs/app/building-your-application/optimizing/fonts) to automatically optimize and load [Geist](https://vercel.com/font), a new font family for Vercel.

## Learn More

To learn more about Next.js, take a look at the following resources:

- [Next.js Documentation](https://nextjs.org/docs) - learn about Next.js features and API.
- [Learn Next.js](https://nextjs.org/learn) - an interactive Next.js tutorial.

You can work entirely from this local project; use the [Next.js Documentation](https://nextjs.org/docs) for framework details.

## Production build (local)

```bash
npm run build && npm start
```

Serve on your own host or reverse proxy — no external deployment service is required.

Check out the [Next.js deployment documentation](https://nextjs.org/docs/app/building-your-application/deploying) for hosting options if you need them.
