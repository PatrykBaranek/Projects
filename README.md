This is a [Next.js](https://nextjs.org) project with a minimal [Better Auth](https://www.better-auth.com/) setup.

## Better Auth setup

1. Install dependencies.
2. Copy `.env.example` to `.env`.
3. Set `BETTER_AUTH_SECRET` to a random secret with at least 32 characters.
4. Set `BETTER_AUTH_URL` to your app URL.
5. Start the dev server.

```bash
pnpm dev
```

The Better Auth route handler is mounted at `/api/auth/[...all]`.

Current source files:

- `lib/auth.ts`: Better Auth server configuration.
- `lib/auth-client.ts`: client helper and hooks.
- `app/api/auth/[...all]/route.ts`: Next.js route handler bridge.

## Notes

- Static export mode was removed from `next.config.ts` because Better Auth requires server-side route handlers.
- The current setup is intentionally minimal and stateless. Add providers or database-backed auth methods when you decide on a sign-in flow.
