# Static build of the Majmoo' al-Fatawa site, served by nginx.
# Build context: the repository root (needs ../mdx). In Coolify: base directory "/",
# Dockerfile "/web/Dockerfile", port 80, build arg SITE_URL=https://<domain>.
FROM node:24-slim AS build
WORKDIR /repo/web
ENV NEXT_TELEMETRY_DISABLED=1
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY mdx /repo/mdx
COPY web /repo/web
ARG SITE_URL
ENV SITE_URL=${SITE_URL}
RUN test -n "$SITE_URL" || (echo "SITE_URL build arg is required (canonical URLs, sitemap)" && exit 1)
# next build -> out/, then pagefind indexes out/ for search
RUN npm run build

FROM nginx:1.27-alpine
COPY web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /repo/web/out /usr/share/nginx/html
EXPOSE 80
