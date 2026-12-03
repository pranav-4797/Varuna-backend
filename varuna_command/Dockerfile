FROM nginx:1.27-alpine
COPY . /usr/share/nginx/html
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY 40-config.sh /docker-entrypoint.d/40-config.sh
RUN chmod +x /docker-entrypoint.d/40-config.sh && rm -f /usr/share/nginx/html/Dockerfile /usr/share/nginx/html/*.sh /usr/share/nginx/html/nginx.conf.template
ENV PORT=8080
EXPOSE 8080
