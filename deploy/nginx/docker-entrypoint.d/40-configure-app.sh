#!/bin/sh
set -eu

is_true() {
    case "${1:-}" in
        1|true|TRUE|True|yes|YES|on|ON)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

NGINX_ENABLE_HTTPS="${NGINX_ENABLE_HTTPS:-true}"
NGINX_SERVER_NAME="${NGINX_SERVER_NAME:-localhost}"
NGINX_API_UPSTREAM="${NGINX_API_UPSTREAM:-http://api:8000}"
NGINX_UI_UPSTREAM="${NGINX_UI_UPSTREAM:-http://api:8000}"
NGINX_SELF_SIGNED_DAYS="${NGINX_SELF_SIGNED_DAYS:-365}"

CERT_DIR="/etc/nginx/certs"
CERT_FILE="${NGINX_SSL_CERT_FILE:-${CERT_DIR}/dev-selfsigned.crt}"
KEY_FILE="${NGINX_SSL_KEY_FILE:-${CERT_DIR}/dev-selfsigned.key}"

mkdir -p "$(dirname "${CERT_FILE}")"
mkdir -p "$(dirname "${KEY_FILE}")"

write_common_proxy_locations() {
    cat <<EOF
        location = /v1/chat/stream {
            proxy_pass ${NGINX_API_UPSTREAM}/v1/chat/stream;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
            proxy_set_header Connection "";
            proxy_buffering off;
            proxy_cache off;
            chunked_transfer_encoding off;
        }

        location /auth/ {
            limit_req zone=auth_limit burst=10 nodelay;
            proxy_pass ${NGINX_API_UPSTREAM};
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location /v1/ {
            proxy_pass ${NGINX_API_UPSTREAM};
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location /v2/ {
            proxy_pass ${NGINX_API_UPSTREAM};
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
            proxy_set_header Connection "";
            proxy_buffering off;
        }

        location = /healthz {
            proxy_pass ${NGINX_API_UPSTREAM}/healthz;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location = /readyz {
            proxy_pass ${NGINX_API_UPSTREAM}/readyz;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location = / {
            return 302 /chat;
        }

        location = /chat {
            proxy_pass ${NGINX_UI_UPSTREAM}/chat;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location = /research {
            proxy_pass ${NGINX_UI_UPSTREAM}/research;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location = /app {
            proxy_pass ${NGINX_UI_UPSTREAM}/app;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location / {
            proxy_pass ${NGINX_API_UPSTREAM};
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
            proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }
EOF
}

if is_true "${NGINX_ENABLE_HTTPS}"; then
    if [ ! -f "${CERT_FILE}" ] || [ ! -f "${KEY_FILE}" ]; then
        SAN_ENTRIES="DNS:${NGINX_SERVER_NAME},DNS:localhost,IP:127.0.0.1"
        if [ "${NGINX_SERVER_NAME}" = "_" ]; then
            SAN_ENTRIES="DNS:localhost,IP:127.0.0.1"
        fi

        openssl req \
            -x509 \
            -nodes \
            -newkey rsa:2048 \
            -days "${NGINX_SELF_SIGNED_DAYS}" \
            -keyout "${KEY_FILE}" \
            -out "${CERT_FILE}" \
            -subj "/CN=${NGINX_SERVER_NAME}" \
            -addext "subjectAltName=${SAN_ENTRIES}"
    fi

    cat > /etc/nginx/nginx.conf <<EOF
worker_processes auto;

events {
    worker_connections 1024;
}

http {
    limit_req_zone \$binary_remote_addr zone=auth_limit:10m rate=10r/m;

    map \$http_upgrade \$connection_upgrade {
        default upgrade;
        '' close;
    }

    server {
        listen 80;
        server_name ${NGINX_SERVER_NAME};

        client_max_body_size 50m;
        proxy_read_timeout 86400;
        proxy_send_timeout 86400;
        add_header X-Content-Type-Options nosniff always;
        add_header Referrer-Policy same-origin always;

        location = /nginx-health {
            access_log off;
            add_header Content-Type text/plain;
            return 200 "ok\n";
        }

        location = /healthz {
            proxy_pass ${NGINX_API_UPSTREAM}/healthz;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location = /readyz {
            proxy_pass ${NGINX_API_UPSTREAM}/readyz;
            proxy_http_version 1.1;
            proxy_set_header Host \$host;
            proxy_set_header X-Forwarded-Proto \$scheme;
            proxy_set_header X-Forwarded-Host \$host;
        }

        location / {
            return 301 https://\$host\$request_uri;
        }
    }

    server {
        listen 443 ssl;
        http2 on;
        server_name ${NGINX_SERVER_NAME};

        ssl_certificate ${CERT_FILE};
        ssl_certificate_key ${KEY_FILE};
        ssl_session_timeout 1d;
        ssl_session_cache shared:SSL:10m;
        ssl_protocols TLSv1.2 TLSv1.3;
        ssl_prefer_server_ciphers off;

        client_max_body_size 50m;
        proxy_read_timeout 86400;
        proxy_send_timeout 86400;
        add_header Strict-Transport-Security "max-age=31536000" always;
        add_header X-Content-Type-Options nosniff always;
        add_header Referrer-Policy same-origin always;

        location = /nginx-health {
            access_log off;
            add_header Content-Type text/plain;
            return 200 "ok\n";
        }

$(write_common_proxy_locations)
    }
}
EOF
else
    cat > /etc/nginx/nginx.conf <<EOF
worker_processes auto;

events {
    worker_connections 1024;
}

http {
    limit_req_zone \$binary_remote_addr zone=auth_limit:10m rate=10r/m;

    map \$http_upgrade \$connection_upgrade {
        default upgrade;
        '' close;
    }

    server {
        listen 80;
        server_name ${NGINX_SERVER_NAME};

        client_max_body_size 50m;
        proxy_read_timeout 86400;
        proxy_send_timeout 86400;
        add_header X-Content-Type-Options nosniff always;
        add_header Referrer-Policy same-origin always;

        location = /nginx-health {
            access_log off;
            add_header Content-Type text/plain;
            return 200 "ok\n";
        }

$(write_common_proxy_locations)
    }
}
EOF
fi
