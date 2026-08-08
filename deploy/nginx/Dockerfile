FROM nginx:1.27-alpine

RUN apk add --no-cache openssl

COPY docker-entrypoint.d/40-configure-app.sh /docker-entrypoint.d/40-configure-app.sh

RUN chmod +x /docker-entrypoint.d/40-configure-app.sh
