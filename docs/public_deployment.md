# Optional public deployment

This repository contains a self-hosted CPU configuration; no public MathRank URL is operated by this project. The default local `docker-compose.yaml` stays on loopback. `docker-compose.public.yaml` adds Caddy in front of FastAPI, serves the original 48-prompt CC0 demo corpus, and does not download paid models or official qrels.

On a Linux host with a DNS name pointing to it, Docker Compose, and inbound TCP 80/443, set `MATHRANK_PUBLIC_DOMAIN` to that hostname and run:

```bash
export MATHRANK_PUBLIC_DOMAIN=mathrank.example.org
docker compose -f docker-compose.public.yaml up --build -d
docker compose -f docker-compose.public.yaml ps
curl -fsS "https://$MATHRANK_PUBLIC_DOMAIN/ready"
```

Replace the example hostname with one you control. [Caddy's automatic HTTPS](https://caddyserver.com/docs/automatic-https) provisions and renews a public certificate when DNS and ports are correct. It exposes only Caddy; the application is reachable on the Compose network. The CPU profile exposes Math BM25 and Symbolic; unavailable dense and hybrid methods are shown as such in the interface. Do not mount raw MathNet data, model caches of unknown provenance, or official qrels into this public container.

The API limits text/LaTeX length, top K and inflight requests, bounds symbolic parsing, and does not log query bodies by default. A public operator still needs host firewall, abuse/rate controls appropriate to expected traffic, patching and observability. This configuration has not been deployed to a public host; the documented local Docker smoke test checks the application, not external TLS or DNS.
