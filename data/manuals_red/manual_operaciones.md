# Manual NetOps CaribeNet Telecom

## Error 502 Bad Gateway en NGINX
Causa: El backend no responde.
Solucion:
1. systemctl status app-backend
2. tail -n 50 /var/log/nginx/error.log
3. systemctl restart app-backend && nginx -s reload

## Falla de Enrutamiento BGP
Solucion:
1. show ip bgp summary
2. clear ip bgp * soft

## Politica de Seguridad ISO-27001
Nunca exponer /etc/shadow, .env ni /etc/ssl/private/.
